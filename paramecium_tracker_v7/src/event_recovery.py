"""Read-only per-track trials for event backtracking. World time advances only in the caller."""

from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass
import math


def trial_state(track):
    state = copy(track)
    for key, value in vars(track).items():
        if key == "points":
            # Historical observations are never edited in place by a trial.
            state.points = list(value)
        elif key == "_clean_tmpl":
            # Cached clean appearance template is immutable once built.
            state._clean_tmpl = value
        elif isinstance(value, (list, dict, set)):
            setattr(state, key, deepcopy(value))
    return state


@dataclass
class Recovery:
    start: int
    state: object
    claims: set
    score: float
    baseline: float
    donor: int | None = None
    pair: str | None = None      # bk_pair_compare: "free" / "both" (donor has another blob) / "displace"


class _Pts:
    """minimal track view for overlap_split._template (only .points and optional _clean_tmpl are read)"""
    def __init__(self, points, clean_tmpl=None):
        self.points = points
        self._clean_tmpl = clean_tmpl


class EventRecovery:
    def __init__(self, cfg, predict, cost, update, hold=None, incumbent_cost=None):
        self.cfg = cfg
        self.predict = predict
        self.cost = cost
        self.incumbent_cost = incumbent_cost or cost
        self.update = update
        self.hold = hold
        self.checkpoints = {}
        self.free = {}
        self.owners = {}
        self.observed_blobs = {}
        self.occupied_audit = []
        self.audit = []
        self.clock = []
        self.pending_seeds = {}
        self.seed_audit = []
        self.retry_limit = getattr(cfg, 'bk_retry_limit', 0)
        self.episodes = {}
        self.retry_audit = []
        # 11/25 m 快照（默认关）：保护判据拆成“前身 + 跨越”、切分强制的 0.0 不当好匹配、
        # 两轨一起比较去向、重试按提交计数。只在 bk_retry_limit > 0 时有意义。
        self.pair = bool(getattr(cfg, 'bk_pair_compare', False)) and bool(self.retry_limit)
        self.requested_events = {}
        self.open_starts = {}
        self.seed_tracks = {}
        self.transfer_audit = []
        self.anomalies = {}
        self.established = getattr(cfg, 'bk_min_real', 10)
        self.steal_audit = []
        self.now = (-1, {})      # 当前帧所有匹配轨在匹配前的状态；只活一帧，供评估占用轨用
        # 12/01 bk_share（默认关）：断掉的轨与占用块的主人"合租"同一个块，而不是只能抢。
        # 判据：块的亮度总量更像"主人 + 自己"两只虫（与切分器 flux_count 同一个对数误差比较，不加惩罚）。
        self.share = bool(getattr(cfg, "bk_share", False))
        # 12/01 Layer-1 minimal general fix (default off):
        # sum ALL active owners inside raw_m, use real target distance + speed-attenuated reversal loss,
        # require c is not None (no out-of-radius bypass), and allow rolling back past prior share points.
        self.share_v2 = bool(getattr(cfg, "bk_share_v2", False))
        # 12/02 r5_v5 (default off): use max(instantaneous, pre-contact stable) velocity for reversal loss,
        # and tag newly shared guest tracks so they cannot out-vote the continuous owner on a flux_single blob.
        self.share_v3 = bool(getattr(cfg, "bk_share_v3", False))
        self.share_ctx = None          # (overlap_split cfg, template gate)，由 tracker 每帧设置
        self.share_audit = []
        self.last_committed = []       # [(tid, start_frame)] committed in the latest handle() call

    def register_start(self,t,f,b):
        xy = (b.x, b.y)
        owners = self.owners[f].get(xy, set())
        if owners - {t.track_id}:
            return
        self.open_starts[f,b.x,b.y]=t.track_id
        self.seed_tracks[t.track_id]=t
        self.observed_blobs[f][b.x,b.y]=b
        self.owners[f][b.x,b.y]={t.track_id}
        if not any((c.x,c.y)==(b.x,b.y) for c in self.free[f]):
            self.free[f].append(b)

    def release_start(self,frame,x,y,receiver,active,clock):
        owner=self.open_starts.pop((frame,x,y),None)
        if owner is None or owner==receiver:return
        donor=active.get(owner,self.seed_tracks[owner])
        donor.points=[p for p in donor.points if not (p["frame"]==frame and (p["x"],p["y"])==(x,y))]
        if not any(p["point_type"]=="local_detection" for p in donor.points):
            donor.points.clear()
            active.pop(owner,None)
        self.checkpoints.get(owner,{}).pop(frame,None)
        if getattr(self.cfg,'bk_anomaly_events',False):
            self.add_anomaly(receiver,frame,'seed_claim',x,y,peers=str(owner),winner=receiver,source='seed_start')
        self.transfer_audit.append(dict(frame=clock,start=frame,source_owner=owner,receiver=receiver,x=x,y=y))

    def add_anomaly(self,tid,frame,kind,x,y,**details):
        events=self.anomalies.setdefault(tid,{})
        key=(frame,kind,x,y)
        record=events.setdefault(key,dict(frame=frame,track_id=tid,kind=kind,x=x,y=y,last_consulted=None))
        record.update(details)

    def anomaly_events(self,tid,frame):
        events=[]
        for row in self.anomalies.get(tid,{}).values():
            f=row["frame"]
            if f<frame and self._stamp(tid,f) is not None:
                row["last_consulted"]=frame
                events.append(dict(frame=f,kind=row["kind"],suspicious=False,tracks={tid},cost=row.get("cost")))
        return events

    def remember_now(self, frame, track):
        """Pre-match state of an ordinarily matched track, for this frame only. Without it an
        incumbent whose match was uncontested and cheap could not be evaluated at all."""
        if self.now[0] != frame:
            self.now = (frame, {})
        shell = copy(track)
        shell.points = track.points[-max(2, getattr(self.cfg, "dual_mem_n", 2)):]
        state = trial_state(shell)
        state.points = [dict(p) for p in state.points]
        self.now[1][track.track_id] = state

    def _stamp(self, tid, frame):
        s = self.checkpoints.get(tid, {}).get(frame)
        if s is None and self.pair and self.now[0] == frame:
            s = self.now[1].get(tid)
        return s

    def _new_episode(self, frame):
        return dict(origin=frame, fork=None, starts=[], tried=set(),
                    commits=0, committed_at=None)

    def _share_eval(self, frame, b, lost, owner_points, prediction, *, owner_id=None, owner_track=None, active=None):
        """None when it cannot be judged; else dict with F, masses, whether 'present_owners + lost' explains the blob's
        raw uncleaned brightness better than 'present_owners alone', and motion distance/loss."""
        if not self.share or self.share_ctx is None or getattr(b, "exclusive_observation", False):
            return None
        import cv2
        import numpy as _np
        import overlap_split as _OS
        img = _OS._ENH.get(frame)
        if img is None:
            return None
        os_cfg, gate = self.share_ctx
        # 12/01 口径修复：F 与距离都在未清理的原始连通域（enh >= gate）上算，与 _template 同一尺度；
        # 避免 b.mask（中值清理后的亮核）只有原始连通域 15% 面积导致误判单虫。
        h_crop = max(int(getattr(os_cfg, "tmpl_half", 30)) * 2, 64)
        crop, cx0, cy0 = _OS._crop(img, b.x, b.y, h_crop)
        fg = (crop >= gate).astype(_np.uint8)
        raw_m = None
        if fg.any():
            n_cc, lab = cv2.connectedComponents(fg, connectivity=8)
            if n_cc > 1:
                ys_f, xs_f = _np.nonzero(fg)
                d2 = (xs_f - h_crop) ** 2 + (ys_f - h_crop) ** 2
                i_near = int(_np.argmin(d2))
                if d2[i_near] <= 9:
                    raw_m = lab == lab[ys_f[i_near], xs_f[i_near]]
                    F = float(crop[raw_m].sum())
                    ys, xs = _np.nonzero(raw_m)
                    ox0, oy0 = cx0, cy0
        if raw_m is None:
            if getattr(b, "mask", None) is None:
                return None
            m = _np.asarray(b.mask).astype(bool)
            h, w = m.shape
            sub = img[int(b.y0):int(b.y0) + h, int(b.x0):int(b.x0) + w]
            if sub.shape != m.shape or not m.any():
                return None
            F = float(sub[m].sum())
            ys, xs = _np.nonzero(m)
            ox0, oy0 = int(b.x0), int(b.y0)
        owner_tmpl = getattr(owner_track, "_clean_tmpl", None) if owner_track is not None else None
        lost_tmpl = getattr(lost, "_clean_tmpl", None)
        To = _OS._template(_Pts(owner_points, owner_tmpl), os_cfg, gate)
        Tl = _OS._template(_Pts(lost.points, lost_tmpl), os_cfg, gate)
        if To is None or Tl is None:
            return None
        mo, ml = float(To["patch"].sum()), float(Tl["patch"].sum())
        if self.share_v2 and active is not None and raw_m is not None:
            rh, rw = raw_m.shape
            co_ids = {owner_id} if owner_id is not None else set()
            for xy_o, ows_o in self.owners.get(frame, {}).items():
                ix_o = int(round(xy_o[0])) - ox0
                iy_o = int(round(xy_o[1])) - oy0
                if 0 <= ix_o < rw and 0 <= iy_o < rh and raw_m[iy_o, ix_o]:
                    for oid in ows_o:
                        if oid != lost.track_id and oid in active:
                            co_ids.add(oid)
            for oid in co_ids:
                if oid == owner_id:
                    continue
                t_co = active.get(oid)
                if t_co is None:
                    continue
                pts_co = t_co.points[:-1] if (t_co.points and t_co.points[-1]["frame"] == frame) else t_co.points
                T_co = _OS._template(_Pts(pts_co, getattr(t_co, "_clean_tmpl", None)), os_cfg, gate)
                if T_co is not None:
                    mo += float(T_co["patch"].sum())
        e1 = abs(math.log(max(F, 1e-9) / max(mo, 1e-9)))
        e2 = abs(math.log(max(F, 1e-9) / max(mo + ml, 1e-9)))
        px, py, R = prediction
        vx = float(getattr(lost, "vx", 0.0) or 0.0)
        vy = float(getattr(lost, "vy", 0.0) or 0.0)
        sp = math.hypot(vx, vy)
        lx = float(getattr(lost, "last_real_x", b.x))
        ly = float(getattr(lost, "last_real_y", b.y))
        d_back = max(0.0, -((b.x - lx) * vx + (b.y - ly) * vy) / sp) if sp > 1e-6 else 0.0
        L_body = math.sqrt(max(float(Tl["mask"].sum()), 1.0))
        if self.share_v2:
            d = math.hypot(b.x - px, b.y - py)
            speed_w = math.tanh(sp / max(L_body, 1.0))
            rev_loss = speed_w * math.expm1(min(d_back / L_body, 10.0))
            if self.share_v3 and hasattr(lost, "get_stable_velocity"):
                svx, svy = lost.get_stable_velocity()
                ssp = math.hypot(float(svx), float(svy))
                if ssp > 1e-6:
                    d_back_s = max(0.0, -((b.x - lx) * float(svx) + (b.y - ly) * float(svy)) / ssp)
                    rev_loss_s = math.tanh(ssp / max(L_body, 1.0)) * math.expm1(min(d_back_s / L_body, 10.0))
                    if rev_loss_s > rev_loss:
                        rev_loss = rev_loss_s
            kin_loss = (d / max(float(R), 1e-6)) ** 2 + rev_loss
        else:
            d = float(_np.min(_np.hypot(xs + ox0 - px, ys + oy0 - py)))
            rev_loss = math.expm1(min(d_back / L_body, 10.0))
            kin_loss = d / max(float(R), 1e-6) + rev_loss
        two_better = bool(e2 + kin_loss < e1)
        return dict(F=F, m_owner=mo, m_lost=ml, e_one=e1, e_two=e2,
                    kin_loss=kin_loss, two=two_better, dist=d, R=float(R))

    def _point_cost(self, track_id, p):
        """Recorded cost of a real point. A forced split match is written as 0.0, which is
        'no cost', not 'good': recompute it from the pre-match checkpoint when one exists,
        otherwise count it as the low-similarity gate."""
        c = float(p.get("match_cost") or 0.0)
        if not self.pair or not str(p.get("match_stage", "")).startswith("pos_split"):
            return c
        stamp = self.checkpoints.get(track_id, {}).get(p["frame"])
        b = self.observed_blobs.get(p["frame"], {}).get((p["x"], p["y"]))
        if stamp is not None and b is not None and stamp.last_real_frame < p["frame"]:
            r = self.cost(stamp, b, self.predict(stamp))
            return 1.0 if r is None else r
        return self.cfg.bk_event_cost

    def owner_protected(self, other, stamp, b, frame):
        """(protected, recomputed cost). Two separate questions, neither looks at how long
        the incumbent lived AFTER the disputed frame:
        前身 -- was it an established track before this frame (same bar as being eligible
                for backtracking itself: bk_min_real real points in its last 60)?
        跨越 -- does this blob continue that track, judged from its state BEFORE the match
                (so a forced-split 0.0 or a recorded cost says nothing by itself)?"""
        if getattr(other, "_probation", False):
            c = self.incumbent_cost(stamp, b, self.predict(stamp)) if getattr(self.cfg, "protect_continuous_claims", False) else self.cost(stamp, b, self.predict(stamp))
            return False, c
        if getattr(self.cfg, "protect_continuous_claims", False):
            c = self.incumbent_cost(stamp, b, self.predict(stamp))
            continuous = stamp.missed == 0 and stamp.last_real_frame == frame - 1
            if continuous and self.share_v3 and getattr(other, "_share_guest_f", -999) >= frame - 2:
                continuous = False
            if continuous and getattr(self.cfg, "no_split_claim_priority", False):
                split_run = 0
                for p in reversed(other.points[:-1] if other.points and other.points[-1]["frame"] == frame else other.points):
                    if p.get("point_type") != "local_detection":
                        break
                    if str(p.get("match_stage", "")).startswith("pos_split"):
                        split_run += 1
                    else:
                        break
                if split_run >= 2:
                    continuous = False
            same_event = frame in self.requested_events.get(other.track_id, ())
            if getattr(self.cfg, "bk_contact_pair", False):
                # 主线规则：保护的是"老"主人 -- 争议帧之前已走稳（与回溯自身资格同一门槛）
                before = sum(1 for p in other.points[-60:]
                             if p["frame"] < frame and p["point_type"] == "local_detection")
                continuous = continuous and before >= self.established
            # Missing evidence is not evidence of a poor match.
            return continuous and not same_event and (c is None or c <= self.cfg.bk_event_cost), c
        c = self.cost(stamp, b, self.predict(stamp))
        before = sum(1 for p in other.points[-60:]
                     if p["frame"] < frame and p["point_type"] == "local_detection")
        return (before >= self.established and c is not None and c <= self.cfg.bk_event_cost), c

    def remember(self, frame, track):
        # Prediction and appearance only consult a short suffix. The committed prefix
        # stays on the live track; never retain a full trajectory copy at every event.
        shell = copy(track)
        shell.points = track.points[-max(2, getattr(self.cfg, "dual_mem_n", 2)) :]
        state = trial_state(shell)
        state.points = [dict(p) for p in state.points]
        self.checkpoints.setdefault(track.track_id, {})[frame] = state

    def finish_observations(self, frame, tracks, candidates, assigned, extra_owners=None):
        owners = {}
        observed = {}
        for t in tracks:
            if not t.points:
                continue
            p = t.points[-1]
            if p["frame"] == frame and p["point_type"] == "local_detection":
                xy = (p["x"], p["y"])
                owners.setdefault(xy, set()).add(t.track_id)
                b = t.last_blob
                if b is not None and xy == (b.x, b.y):
                    observed[xy] = b
        if extra_owners:
            # 11/30 reverse_copy with backtracking: forward observations of this frame (read from the forward
            # run) are owned -- never offered as free blobs; a walker can still win them in the ordinary vote
            for xy, (tid, b) in extra_owners.items():
                owners.setdefault(xy, set()).add(tid)
                observed.setdefault(xy, b)
        self.owners[frame] = owners
        observed.update({(b.x, b.y): b for b in candidates if (b.x, b.y) in owners})
        self.observed_blobs[frame] = observed
        owned_parents = {
            (b.x0, b.y0, b.mask.shape)
            for b in candidates
            if (b.x, b.y) in owners and getattr(b, "mask", None) is not None
        }
        def _parent_clear(b):
            return getattr(b, "mask", None) is None or (b.x0, b.y0, b.mask.shape) not in owned_parents

        self.free[frame] = [
            b
            for i, b in enumerate(candidates)
            if i not in assigned
            and b.area >= self.cfg.bk_unused_min_area
            and b.brightness >= self.cfg.bk_unused_min_bright
            and all(math.hypot(b.x - x, b.y - y) > 1 for x, y in owners)
            and _parent_clear(b)
        ]

    def _rank(self, state, frame, own_observation=None):
        pred = self.predict(state)
        options = []
        for b in self.free[frame]:
            xy = (b.x, b.y)
            if any(
                math.hypot(xy[0] - x, xy[1] - y) <= 1
                and not (xy==(x,y) and self.owners[frame][xy]=={self.open_starts.get((frame,x,y))})
                for x, y in self.owners[frame]
            ):
                continue
            if self.open_starts.get((frame,*xy))==state.track_id:
                continue
            c = self.cost(state, b, pred)
            if c is not None:
                if (frame, *xy) in self.open_starts:
                    # 认领新轨首点（将销毁新轨）必须满足合格匹配门限，且久丢轨不许逆着自身运动方向倒跳吞掉反向新虫
                    gate_c = getattr(self.cfg, "bk_event_cost", None)
                    if gate_c is not None and c > gate_c:
                        continue
                    sp_st = math.hypot(getattr(state, "vx", 0.0), getattr(state, "vy", 0.0))
                    if getattr(state, "missed", 0) >= 2 and sp_st >= 2.0:
                        along = ((b.x - state.last_real_x) * state.vx + (b.y - state.last_real_y) * state.vy) / sp_st
                        if along < -6.0:
                            continue
                options.append((c, b))
        if own_observation is not None:
            xy = (own_observation["x"], own_observation["y"])
            b = self.observed_blobs[frame].get(xy)
            if b is not None and (
                (state.track_id in self.owners[frame].get(xy, ()))
                if self.share_v2
                else (self.owners[frame].get(xy) == {state.track_id})
            ):
                c = self.cost(state, b, pred)
                if c is not None:
                    options.append((c, b))
        return sorted(options, key=lambda v: v[0])

    def owner_uncertain(self, track):
        """Use only evidence already available on the incumbent's original path."""
        last = track.points[-1]
        gate = self.cfg.bk_event_cost
        cost = last.get("match_cost")
        if cost is None or not math.isfinite(cost) or cost <= gate:
            return False
        # One weak assignment after a run of good ordinary matches is insufficient
        # for immediate displacement. This includes the case with no future frame yet.
        history = track.points[-4:-1]
        for offset, point in enumerate(reversed(history), start=1):
            c = point.get("match_cost")
            if (point["frame"] != last["frame"] - offset or point["point_type"] != "local_detection"
                    or point.get("match_stage") not in ("mutual_match", "hungarian_match", "dynamic_continuation")
                    or c is None or not math.isfinite(c) or c > gate):
                return True
        return len(history) < 3

    def propose(self, track, frame, events, *, episode=None, active=None, protected=()):
        checkpoints = self.checkpoints.get(track.track_id, {})
        starts = list(dict.fromkeys([frame] + [e["frame"] for e in events]))
        if episode is not None and episode["fork"] is not None:
            starts = list(dict.fromkeys([episode["fork"], *episode["starts"], *starts]))
        if episode is not None:
            episode["starts"] = list(starts)
        # 先跨全部起算帧找无主路径。占用块只能在当前帧交换，留到最后一次扫描。
        paired = self.pair and episode is not None
        passes = [(start, False) for start in starts]
        if paired:
            passes.append((frame, True))
        for start, owned_only in passes:
            before = checkpoints.get(start)
            if before is None:
                continue
            prefix = [p for p in track.points if p["frame"] < start]
            if not prefix or not before.points:
                continue
            anchor = before.points[-1]
            if any(
                prefix[-1][k] != anchor[k] for k in ("frame", "x", "y", "point_type")
            ):
                continue
            old = track.points[len(prefix) :]
            prediction = self.predict(before)
            # The ledger is taken at frame end, after rescue and seeding. Only
            # identify real owners; proximity on its own does not authorize a swap.
            for xy, b in (() if owned_only else self.observed_blobs[start].items()):
                owners = self.owners[start].get(xy, set()) - {track.track_id}
                if owners:
                    c = self.cost(before, b, prediction)
                    if c is not None:
                        self.occupied_audit.append(
                            dict(
                                frame=frame,
                                event_frame=start,
                                track_id=track.track_id,
                                owners=";".join(map(str, sorted(owners))),
                                x=b.x,
                                y=b.y,
                                candidate_source=getattr(b, "source", "detector"),
                                cost=c,
                            )
                        )

            original = {
                p["frame"]: p for p in old if p["point_type"] == "local_detection"
            }
            old_real = len(original)
            # Only replace an unclaimed path. Owned histories need a separate exchange
            # of both identities and all associated state, never a guess from nearby IDs.
            if any(
                p["point_type"] == "local_detection"
                and (
                    (
                        track.track_id not in self.owners[p["frame"]].get((p["x"], p["y"]), ())
                        or (
                            active is not None
                            and any(
                                o != track.track_id and o not in active
                                for o in self.owners[p["frame"]].get((p["x"], p["y"]), ())
                            )
                        )
                    )
                    if self.share_v2
                    else (self.owners[p["frame"]].get((p["x"], p["y"])) != {track.track_id})
                )
                for p in old
            ):
                continue
            before_score = sum(
                1.0 - self._point_cost(track.track_id, p)
                for p in old
                if p["point_type"] == "local_detection"
            )
            trials = []
            donor_alt = {}
            share_opts = set()
            options = [] if owned_only else [(cost, b, None) for cost, b in self._rank(before, start)]
            if episode is not None and start == frame and track.track_id not in protected and (owned_only or not paired):
                for xy, owners in self.owners[frame].items():
                    if len(owners) != 1:
                        continue
                    owner = next(iter(owners))
                    if owner == track.track_id or self.open_starts.get((frame,*xy))==owner:
                        continue
                    b = self.observed_blobs[frame].get(xy)
                    c = self.cost(before, b, prediction) if (self.pair and b is not None) else None

                    def why(reason, incumbent=None, _o=owner, _xy=xy, _c=c):
                        # 只记断掉的轨够得着的占用块：为什么拿 / 为什么没拿
                        if self.pair and _c is not None:
                            self.steal_audit.append(dict(frame=frame, track_id=track.track_id, owner=_o,
                                x=_xy[0], y=_xy[1], cost=_c, owner_cost=incumbent, reason=reason))
                    if owner in protected or owner not in active:
                        why("owner_in_contact_or_handled"); continue
                    stamp = self._stamp(owner, frame)
                    other = active[owner]
                    if stamp is None or not stamp.points or len(other.points) < 2:
                        why("owner_not_from_matching"); continue   # 新种子 / 救援拿到的块：归种子接回处理
                    if any(other.points[-2][k] != stamp.points[-1][k] for k in ("frame","x","y","point_type")) or other.points[-1]["frame"] != frame:
                        why("owner_checkpoint_stale"); continue
                    if b is None:
                        continue
                    if self.share and self.pair and self.share_ctx is not None:
                        _pad_pre = 0.0 if self.share_v2 else float(getattr(self.share_ctx[0], "tmpl_half", 30))
                        if math.hypot(b.x - prediction[0], b.y - prediction[1]) <= prediction[2] + _pad_pre:
                            sh = self._share_eval(frame, b, track, other.points[:-1], prediction,
                                                  owner_id=owner, owner_track=other, active=active)
                            if sh is not None:
                                ok_share = sh["two"] and sh["dist"] <= sh["R"] and ((not self.share_v2) or (c is not None))
                                self.share_audit.append(dict(frame=frame, track_id=track.track_id, owner=owner,
                                    x=b.x, y=b.y, cost=c, accepted=int(ok_share),
                                    **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in sh.items()}))
                                if ok_share:
                                    options.append((c if c is not None else self.cfg.bk_event_cost, b, owner))
                                    share_opts.add(id(b))
                                    continue
                    if self.pair:
                        protected_, incumbent = self.owner_protected(other, stamp, b, frame)
                        if protected_:
                            why("owner_protected", incumbent); continue
                    else:
                        if not self.owner_uncertain(other):
                            continue
                        incumbent = self.cost(stamp, b, self.predict(stamp))
                        c = self.cost(before, b, prediction)
                    if c is not None and (incumbent is None or c < incumbent):
                        options.append((c, b, owner))
                        # Where would the incumbent go? Another unused blob it can reach
                        # from its own pre-match state means both tracks continue.
                        donor_alt[owner] = bool(self._rank(stamp, frame))
                        why("option_both" if donor_alt[owner] else "option_displace", incumbent)
                    else:
                        why("owner_fits_better", incumbent)
            if self.pair:
                # 规则：先试无主块，再试两条都能延续的换法，最后才是把对方挤掉
                options.sort(key=lambda item: (
                    0 if item[2] is None else (1 if id(item[1]) in share_opts
                                               else (2 if donor_alt.get(item[2]) else 3)),
                    item[0],
                ))
            else:
                options.sort(key=lambda item: item[0])
            if episode is None:
                options = options[:self.cfg.bk_cand_max]
            for initial_cost, first, donor in options:
                if episode is not None:
                    key = (start, first.x, first.y)
                    if key in episode["tried"]:
                        continue
                    if self.pair:
                        # 5 次按“提交”计（含第一次）；评估后没通过的只进排除表
                        if episode["commits"] >= self.retry_limit:
                            break
                    elif len(episode["tried"]) >= self.retry_limit:
                        break
                    episode["tried"].add(key)
                    self.retry_audit.append(dict(track_id=track.track_id, frame=frame,
                        origin=episode["origin"],
                        attempt=episode["commits"] + 1 if self.pair else len(episode["tried"]),
                        start=start, x=first.x, y=first.y, owner=donor))
                state = trial_state(before)
                claims = set()
                score = 0.0
                for f in range(start, frame + 1):
                    if f == start:
                        c, b = initial_cost, first
                    else:
                        own_obs = original.get(f)
                        options_f = self._rank(state, f, own_obs)
                        if not options_f:
                            if (
                                f in original
                                or f == frame
                                or self.hold is None
                                or state.missed >= getattr(self.cfg, "max_missed_frames", 5)
                            ):
                                break
                            self.hold(state, f)
                            continue
                        c, b = options_f[0]
                    self.update(state, f, b, c)
                    claims.add((f, b.x, b.y))
                    score += 1.0 - c
                shared = id(first) in share_opts
                # 12/01 合租不套用防强抢的 bk_margin=0.5 硬门槛：已通过无量纲亮度模型比较（两虫优于单虫）且在搜索范围内
                beat_full = len(claims) > old_real and (shared or score > before_score + self.cfg.bk_margin)
                if state.last_real_frame == frame and beat_full:
                    trials.append(Recovery(start, state, claims, score, before_score, None if shared else donor,
                        (None if not self.pair else "share" if shared else "free" if donor is None
                         else "both" if donor_alt.get(donor) else "displace")))
                    if episode is not None:
                        # The next distinct fork stays available if this track breaks again.
                        break
            if trials:
                trials.sort(key=lambda t: t.score, reverse=True)
                if (
                    len(trials) == 1
                    or trials[0].score > trials[1].score + self.cfg.bk_margin
                ):
                    best = trials[0]
                    best.state.points = prefix + [
                        p for p in best.state.points if p["frame"] >= start
                    ]
                    return best
        return None

    def unique_seed_match(self, state, frame):
        """Require one plausible actual observation, including the current owners."""
        prediction = self.predict(state)
        choices = []
        for b in [*self.free[frame], *self.observed_blobs[frame].values()]:
            cost = self.cost(state, b, prediction)
            if cost is not None and 1 - cost > self.cfg.bk_margin:
                choices.append((cost, b))
        if len(choices) == 1:
            cost, b = choices[0]
            owners = self.owners[frame].get((b.x, b.y), set())
            if len(owners) == 1:
                return next(iter(owners)), cost, b
        return None

    def check_seed_tails(self, frame, active, breaks, grouped, commit):
        # Only an entire, newly born, two-point donor can be moved automatically.
        # A donor with its own earlier history is never consumed by this operation.
        proposals = []
        for (tid, owner), before in self.pending_seeds.items():
            receiver, donor = active.get(tid), active.get(owner)
            if (
                receiver is None
                or donor is None
                or receiver.last_real_frame != frame - 2
            ):
                continue
            if grouped.intersection((tid, owner)) or len(donor.points) != 2:
                continue
            if [p["frame"] for p in donor.points] != [frame - 1, frame]:
                continue
            if self.retry_limit:
                # A birth is not a match. Protect the subsequent real assignment.
                if not self.owner_uncertain(donor):
                    continue
            if any(p["point_type"] != "local_detection" for p in donor.points):
                continue
            baseline = [p for p in receiver.points if p["frame"] < frame - 1]
            if not baseline or baseline[-1]["frame"] != before.last_real_frame:
                continue
            trial = trial_state(before)
            scores = []
            for f in (frame - 1, frame):
                match = self.unique_seed_match(trial, f)
                if match is None or match[0] != owner:
                    break
                _, cost, b = match
                self.update(trial, f, b, cost)
                scores.append(cost)
            if len(scores) == 2:
                trial.points = baseline + trial.points[-2:]
                proposals.append((tid, owner, trial, scores))
        self.pending_seeds.clear()
        for tid, owner, trial, scores in proposals:
            conflict = any(
                other_tid != tid and other_owner == owner
                for other_tid, other_owner, _, _ in proposals
            )
            accepted = commit and not conflict
            self.seed_audit.append(
                dict(
                    frame=frame,
                    start=frame - 1,
                    track_id=tid,
                    source_owner=owner,
                    decision=(
                        "attached"
                        if accepted
                        else ("conflict" if conflict else "observe_only")
                    ),
                    first_cost=scores[0],
                    second_cost=scores[1],
                    **(dict(donor_cost=active[owner].points[-1].get("match_cost")) if self.retry_limit else {}),
                )
            )
            if accepted:
                active[tid] = trial
                del active[owner]
                for p in trial.points[-2:]:
                    self.owners[p["frame"]][(p["x"], p["y"])] = {tid}
                self.checkpoints.pop(owner, None)
                self.checkpoints.pop(tid, None)
        newborns = {
            t.track_id
            for t in active.values()
            if len(t.points) == 1
            and t.points[0]["frame"] == frame
            and t.points[0]["match_stage"] in ("new_free_seed", "dim_seed")
        } - grouped
        for tid, _, _ in breaks:
            if (
                tid not in active
                or active[tid].last_real_frame != frame - 1
                or tid in grouped
            ):
                continue
            before = self.checkpoints.get(tid, {}).get(frame)
            if before is None:
                continue
            if newborns:
                match = self.unique_seed_match(before, frame)
                if match is not None and match[0] in newborns:
                    self.pending_seeds[(tid, match[0])] = before

    def handle_cascade(self, frame, active, breaks, find_events, grouped, outside_wall, commit=True):
        pending = list(breaks)
        processed = set()
        total = 0
        while True:
            displaced = []
            self.handle(frame, active, pending, find_events, commit,
                        protected=grouped | processed, displaced=displaced)
            total += self.clock.pop()["handled"]
            processed.update(tid for tid, _, _ in pending)
            pending = [(tid, frame, {}) for tid in dict.fromkeys(displaced)
                       if tid not in processed and outside_wall(tid)]
            if not pending:
                break
        self.clock.append(dict(frame=frame, breaks=total, handled=total))

    def _install_trial(self, tid, trial, active, frame):
        old = active[tid]
        for p in old.points:
            if (
                p["frame"] >= trial.start
                and p["point_type"] == "local_detection"
            ):
                owners = self.owners[p["frame"]]
                xy = (p["x"], p["y"])
                if xy in owners:
                    owners[xy].discard(tid)
                    if not owners[xy]:
                        del owners[xy]
                        previous_blob = self.observed_blobs[p["frame"]].get(xy)
                        if previous_blob is not None:
                            self.free[p["frame"]].append(previous_blob)
        active[tid] = trial.state
        if self.share_v3 and trial.pair == "share":
            trial.state._share_guest_f = frame
        if tid in self.seed_tracks:self.seed_tracks[tid]=trial.state
        newly_owned = {}
        for f, x, y in trial.claims:
            self.release_start(f,x,y,tid,active,frame)
            if (trial.pair == "share" or self.share_v2) and self.owners[f].get((x, y)):
                self.owners[f][(x, y)].add(tid)     # 合租或回滚重用原共享点：保留共主，自己加入
                continue
            self.owners[f][(x, y)] = {tid}
            newly_owned[f] = (x, y)
        for f, xy in newly_owned.items():
            found_b = next((b for b in self.free[f] if (b.x, b.y) == xy), None)
            if found_b is not None:
                self.observed_blobs[f][xy] = found_b
            elif xy not in self.observed_blobs[f]:
                raise StopIteration(f"missing blob at frame={f}, xy={xy}")
            self.free[f] = [b for b in self.free[f] if (b.x, b.y) != xy]

    def handle(self, frame, active, breaks, find_events, commit=True, protected=(), displaced=None):
        # All proposals see identical final ownership for this frame. Conflicts defer
        # both claimants, so loop order cannot assign an observation twice.
        requests = {}
        events = {tid: find_events(tid, frame) for tid, _, _ in breaks}
        self.requested_events = ({tid: {frame, *(e["frame"] for e in items)}
                                  for tid, items in events.items()}
                                 if getattr(self.cfg, "protect_continuous_claims", False) else {})
        for tid, _, _ in breaks:
            episode = None
            if self.pair:
                # 接回后自己又成了成形的轨（提交之后攒够 bk_min_real 个真实点）-> 这次断是新的断点
                ep = self.episodes.get(tid)
                if ep is not None and ep["committed_at"] is not None and sum(
                        1 for p in active[tid].points[-60:]
                        if p["frame"] > ep["committed_at"] and p["point_type"] == "local_detection"
                ) >= self.established:
                    del self.episodes[tid]
            if self.retry_limit:
                episode = self.episodes.setdefault(tid, self._new_episode(frame))
            requests[tid] = self.propose(active[tid], frame, events[tid],
                                         episode=episode, active=active, protected=protected)
        # Reuse the frame-end one-pixel collision tolerance for competing proposals.
        contested_ids = set()
        claimed = {}
        collision_groups = []
        for tid, proposal in requests.items():
            if proposal is None or proposal.pair == "share":
                continue
            for f, x, y in proposal.claims:
                prior = claimed.setdefault(f, [])
                matched_group = None
                for other, ox, oy in prior:
                    if other != tid and math.hypot(x - ox, y - oy) <= 1.0:
                        contested_ids.update((tid, other))
                        for grp in collision_groups:
                            if other in grp["tids"] and grp["frame"] == f:
                                matched_group = grp
                                break
                        if matched_group is None:
                            matched_group = {"frame": f, "xy": (ox, oy), "tids": [other]}
                            collision_groups.append(matched_group)
                        if tid not in matched_group["tids"]:
                            matched_group["tids"].append(tid)
                prior.append((tid, x, y))
        open_contested = set()
        for tid,proposal in requests.items():
            if proposal is None:continue
            for key in proposal.claims:
                original=self.open_starts.get(key)
                if original!=tid and requests.get(original) is not None:
                    contested_ids.update((original,tid))
                    open_contested.update((original,tid))
        if getattr(self.cfg, "bk_resolve_free_conflict", False) and collision_groups and active is not None:
            # 当无主块仅在一处发生争抢，且某一条成形干净长轨的净增益显著优于高代价弱碎轨时，判给优胜轨而非双杀留空
            tid_group_count = Counter(u for grp in collision_groups for u in grp["tids"])
            for grp in collision_groups:
                gtids = grp["tids"]
                if any(
                    u in open_contested
                    or tid_group_count[u] > 1
                    or requests[u] is None
                    or requests[u].donor is not None
                    or (grp["frame"], *grp["xy"]) in self.open_starts
                    for u in gtids
                ):
                    continue
                scored = []
                for u in gtids:
                    prop = requests[u]
                    gain = float(prop.score - prop.baseline)
                    tr_u = active.get(u)
                    pre_real = [
                        p for p in (tr_u.points[-60:] if tr_u is not None else [])
                        if p["frame"] < prop.start and p.get("point_type") == "local_detection"
                    ]
                    est_clean = (
                        len(pre_real) >= self.established
                        and float(pre_real[-1].get("match_cost") or 0.0) <= 0.30
                    )
                    scored.append((gain, est_clean, u))
                scored.sort(key=lambda item: (item[1], item[0]), reverse=True)
                best_gain, best_clean, best_u = scored[0]
                second_gain, second_clean, _ = scored[1]
                by_gain = sorted(scored, key=lambda item: item[0], reverse=True)
                clear_clean_win = best_clean and not second_clean and best_gain >= by_gain[1][0]
                clear_score_win = by_gain[0][2] == best_u and (by_gain[0][0] - by_gain[1][0]) >= 0.12
                if clear_clean_win or clear_score_win:
                    contested_ids.discard(best_u)
        for tid, trial in requests.items():
            reason = "base"
            owner_cost = None
            if trial is not None:
                contested = tid in contested_ids
                if contested or not commit:
                    reason = "conflict" if contested else "observe_only"
                else:
                    if trial.donor is not None:
                        donor = active[trial.donor]
                        owner_cost = donor.points[-1].get('match_cost')
                        stamp = trial_state(self._stamp(trial.donor, frame))
                        # the displaced track's own backtrack starts from this frame
                        self.checkpoints.setdefault(trial.donor, {}).setdefault(
                            frame, self._stamp(trial.donor, frame))
                        stamp.points = donor.points[:-1]
                        self.hold(stamp, frame)
                        active[trial.donor] = stamp
                        if trial.donor in self.seed_tracks:
                            self.seed_tracks[trial.donor] = stamp
                        xy = (donor.points[-1]["x"], donor.points[-1]["y"])
                        self.owners[frame].pop(xy)
                        self.free[frame].append(self.observed_blobs[frame][xy])
                        if getattr(self.cfg,'bk_anomaly_events',False):
                            for affected,peer in ((tid,trial.donor),(trial.donor,tid)):
                                self.add_anomaly(affected,frame,'displacement',*xy,peers=str(peer),winner=tid,source='backtrack')
                        displaced.append(trial.donor)
                        if self.pair:
                            # 裁决记在输的一方：这一帧的这个块它不能再要回去
                            self.episodes.setdefault(trial.donor, self._new_episode(frame))[
                                "tried"].add((frame, xy[0], xy[1]))
                    if self.pair:
                        ep = self.episodes[tid]
                        ep["commits"] += 1
                        ep["committed_at"] = frame
                    self._install_trial(tid, trial, active, frame)
                    self.last_committed.append((tid, trial.start, list(trial.claims)))
                    # Alternate historical states were not observed on this new path.
                    if self.retry_limit:
                        self.episodes[tid]["fork"] = trial.start
                        for later in list(self.checkpoints[tid]):
                            if later > trial.start:
                                del self.checkpoints[tid][later]
                    else:
                        self.checkpoints[tid].clear()
                    reason = ("event_share" if trial.pair == "share" else
                              "event_owned" if trial.donor is not None else "event_free")
            if self.retry_limit and reason == "base" and (not self.pair or not self.episodes[tid]["commits"]):
                # Exhausted this repair without a replacement. A future independent
                # real-to-missing transition starts a new episode.
                self.episodes.pop(tid, None)
            self.audit.append(
                dict(
                    frame=frame,
                    track_id=tid,
                    chosen=reason,
                    **(dict(donor=trial.donor if trial else None, donor_cost=owner_cost) if self.retry_limit else {}),
                    **(dict(pair=trial.pair if trial else None,
                            attempt=self.episodes[tid]["commits"] if tid in self.episodes else None)
                       if self.pair else {}),
                    contact_start=trial.start if trial else frame,
                    score_base=trial.baseline if trial else None,
                    score_chosen=trial.score if trial else None,
                )
            )
        self.clock.append(dict(frame=frame, breaks=len(breaks), handled=len(requests)))
        for tid in self.episodes.keys() - active.keys():
            del self.episodes[tid]
        for tid in self.checkpoints.keys() - active.keys():
            del self.checkpoints[tid]
