"""Video -> tracks: pick points on the robot, run a tracker, keep the settled frames.

Point selection uses the simulator's segmentation mask as a stand-in for a
promptable segmenter (SAM 2 family on real video), then picks corners inside it.
The simulator's depth render gives each chosen point's true 3D position; that is
used only to score the tracker and the fit, never by the identification itself.
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np

from ..ident.structure import discover
from ..sim.video import run_video
from .trackers import LKTracker, TapirTracker


def _render(robot, mode, cam=0):
    r = robot._renderer or mujoco.Renderer(robot.model, robot.cam["height"], robot.cam["width"])
    robot._renderer = r
    if mode == "depth":
        r.enable_depth_rendering()
    else:
        r.enable_segmentation_rendering()
    r.update_scene(robot.data, camera=robot.cam_names[cam])
    out = r.render().copy()
    r.disable_depth_rendering()
    r.disable_segmentation_rendering()
    return out


def _maps(robot, cam=0):
    """Robot mask (eroded, to stay off silhouette edges), body id and depth per pixel at the home pose."""
    seg = _render(robot, "seg", cam)
    depth = _render(robot, "depth", cam)
    geom = seg[..., 0]
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    body = np.where(is_geom, robot.model.geom_bodyid[np.clip(geom, 0, None)], 0)
    mask = cv2.erode((body > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    return mask, body, depth


def _backproject(robot, px, body, depth, cam=0):
    """Body-local 3D point and link for each home-frame pixel. Used only to score the results."""
    c = robot.cams[cam]
    K, R, t = c["K"], c["R_cw"], c["t_cw"]
    xi, yi = np.round(px).astype(int).T
    z = depth[yi, xi]
    Xc = np.stack([(px[:, 0] - K[0, 2]) / K[0, 0] * z, (px[:, 1] - K[1, 2]) / K[1, 1] * z, z], axis=1)
    Xw = (Xc - t) @ R  # R is world->camera, so R^T maps back
    b_ids = body[yi, xi]
    link = np.array([robot.body_ids.index(b) for b in b_ids])
    local = np.array([robot.data.xmat[b].reshape(3, 3).T @ (Xw[i] - robot.data.xpos[b]) for i, b in enumerate(b_ids)])
    return local, link


def _spread(cand, kept, n, min_distance, seed=0):
    """Up to n candidate pixels, visited in a fixed random order, each at least min_distance from every kept one."""
    kept, new = list(kept), []
    for p in np.random.default_rng(seed).permutation(cand):
        if len(new) >= n:
            break
        if not kept or np.min(np.sum((np.array(kept) - p) ** 2, axis=1)) >= min_distance ** 2:
            kept.append(p)
            new.append(p)
    return np.array(new, np.float32).reshape(-1, 2)


def select_points(robot, rgb: np.ndarray, max_points: int = 150, min_distance: int = 3, fill: bool = False,
                  cam: int = 0):
    """Corners on the robot in the home frame, then evenly spread mask pixels until max_points.
    Returns (pixels [P,2], body-local points [P,3], link [P])."""
    mask, body, depth = _maps(robot, cam)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if getattr(robot, "edge_points", False):  # edge frames: pick points only on (or next to) an edge
        on_edge = cv2.dilate((gray > 60).astype(np.uint8), np.ones((3, 3), np.uint8))
        mask = (mask * on_edge).astype(mask.dtype)
    pts = cv2.goodFeaturesToTrack(gray, max_points, 0.001, min_distance, mask=mask, blockSize=5)
    px = pts.reshape(-1, 2)
    if fill:
        cand = np.argwhere(mask > 0)[:, ::-1].astype(np.float32)
        px = np.concatenate([px, _spread(cand, px, max_points - len(px), min_distance)])
    local, link = _backproject(robot, px, body, depth, cam)
    return px, local, link


def _settle(out, settled, window):
    """Average each point over the frames of its window where the tracker saw it."""
    tracks, visible, weight = [], [], []
    for s in settled:
        p = np.array([out[f][0] for f in window[s]], dtype=float)
        w = np.array([out[f][1] for f in window[s]], dtype=float)
        v = w > 0.5
        cnt = v.sum(0)
        tracks.append(np.where(cnt[:, None] > 0, (p * v[..., None]).sum(0) / np.maximum(cnt, 1)[:, None], p[-1]))
        visible.append(cnt * 2 > len(window[s]))  # visible in most of the window
        weight.append(np.where(visible[-1], (w * v).sum(0) / np.maximum(cnt, 1), 0.0))
    return np.array(tracks), np.array(visible), np.array(weight)


def collect_video_tracks(robot, commands: np.ndarray, tracker: str = "lk", checkpoint: str | None = None,
                         max_points: int = 150, fps: int = 20, move_s: float = 0.8, hold_s: float = 0.5,
                         average_s: float = 0.3, size: int = 256, chunk: int | None = None, fill: bool = False,
                         sweeps: dict | None = None, zoom_last: int = 0,
                         zoom_fallback: bool = False):
    """Returns tracks [T, P, 2], visible [T, P] and weight [T, P] at the settled frames, plus tracker stats.

    fill tops the corners up to max_points with other points on the robot.
    zoom_last (TAPIR only, needs sweeps): after a first pass, find the most distal link from the
    tracks alone, add up to zoom_last points on it, and track its points again with a crop that
    follows it (TapirTracker.track_zoomed). The zoomed pass is far more accurate where it is
    confident, but it is confident less often. zoom_fallback keeps the first pass where the
    zoomed pass is unsure, so the link keeps enough points to be placed.
    weight is the tracker's mean confidence over the frames it saw the point (0 where not visible);
    for lk, which has no confidence, it is 1 where visible. size and chunk are TAPIR's input size and
    frames per chunk.

    The arm holds still for hold_s after each move; tracker output is averaged over the
    last average_s of the hold, which cuts the tracker's frame-to-frame jitter."""
    robot.reset()
    rgb0 = robot.render()
    px, local, link = select_points(robot, rgb0, max_points, fill=fill)
    robot.set_points(local, link)
    per_cmd = int(round(move_s * fps)) + int(round(hold_s * fps))
    settled = [0] + [k * per_cmd for k in range(1, len(commands))]
    n_avg = max(1, int(round(average_s * fps)))
    window = {s: list(range(max(0, s - n_avg + 1), s + 1)) for s in settled}
    window[0] = [0]
    keep_set = {f for w in window.values() for f in w}
    settled_set = set(settled)
    oracle = {}  # link poses at the settled frames, to score the tracks (never used by the fit)

    def pose():
        return robot.data.xpos[robot.body_ids].copy(), robot.data.xmat[robot.body_ids].copy()

    if tracker == "lk":
        trk = LKTracker()
        trk.start(rgb0, px)
        out = {}

        def on_frame(i, rgb):
            if i > 0:
                p, a = trk.step(rgb)
            else:
                p, a = px.copy(), np.ones(len(px), bool)
            if i in keep_set:
                out[i] = (p, a.astype(float))
            if i in settled_set:
                oracle[i] = pose()
    elif tracker == "tapir":
        trk = TapirTracker(checkpoint, size=size, chunk=chunk)
        trk.start(rgb0, px)

        def on_frame(i, rgb):
            if i > 0:
                trk.step(rgb, i, keep=i in keep_set)
            if i in settled_set:
                oracle[i] = pose()
    else:
        raise ValueError(tracker)

    got = run_video(robot, commands, on_frame, fps=fps, move_s=move_s, hold_s=hold_s)
    assert list(got) == settled
    if tracker == "tapir":
        idx, tr, conf = trk.finish(release=not zoom_last)
        out = {f: (tr[j], conf[j]) for j, f in enumerate(idx)}
    tracks, visible, weight = _settle(out, settled, window)
    n_zoom = 0
    if tracker == "tapir" and zoom_last:
        st = discover(tracks, sweeps, 0, visible=visible, commands=commands, serial=True)
        leaf = max(range(len(st.chains)), key=lambda li: (len(st.chains[li]), -li))
        d = np.flatnonzero(st.point_link == leaf)
        if len(d) >= 3:
            robot.reset()  # the extra points are picked in the home frame, like the first ones
            mask, body, depth = _maps(robot)
            near = np.zeros_like(mask)
            for x, y in np.round(px[d]).astype(int):
                cv2.circle(near, (int(x), int(y)), 8, 1, -1)
            cand = np.argwhere((mask > 0) & (near > 0))[:, ::-1].astype(np.float32)
            extra = _spread(cand, px, zoom_last, 2)
            z_tr, z_cf = trk.track_zoomed(np.concatenate([px[d], extra]), tr[:, d], conf[:, d])
            sure = (z_cf[:, :len(d)] > 0.5) | (not zoom_fallback)
            tr[:, d] = np.where(sure[..., None], z_tr[:, :len(d)], tr[:, d])
            conf[:, d] = np.where(sure, z_cf[:, :len(d)], conf[:, d])
            tr, conf = np.concatenate([tr, z_tr[:, len(d):]], 1), np.concatenate([conf, z_cf[:, len(d):]], 1)
            if len(extra):
                e_local, e_link = _backproject(robot, extra, body, depth)
                px, local, link = np.concatenate([px, extra]), np.concatenate([local, e_local]), np.concatenate([link, e_link])
                robot.set_points(local, link)
            out = {f: (tr[j], conf[j]) for j, f in enumerate(idx)}
            tracks, visible, weight = _settle(out, settled, window)
            n_zoom = len(d) + len(extra)
        trk.release()

    def project(pos):
        xpos, xmat = pos
        R = xmat.reshape(-1, 3, 3)[link]
        return robot.project(np.einsum("pij,pj->pi", R, local) + xpos[link])

    orc = np.array([project(oracle[i]) for i in settled])
    err = np.linalg.norm(tracks - orc, axis=-1)
    stats = dict(points=len(px), zoomed_points=n_zoom, frames=int(got[-1]) + 1, visible_frac=float(visible.mean()),
                 err_median_px=float(np.median(err[visible])), err_p90_px=float(np.percentile(err[visible], 90)))
    return tracks, visible, weight, stats


def _seen_by(robot, cam, local, link, maps, depth_tol=0.02):
    """Pixels of body-local points in camera cam at the home pose, and whether that camera sees each
    one: inside the robot mask, on the same link, and not hidden behind something nearer."""
    mask, body, depth = maps
    Xw = np.einsum("pij,pj->pi", robot.data.xmat[np.array(robot.body_ids)[link]].reshape(-1, 3, 3), local) \
        + robot.data.xpos[np.array(robot.body_ids)[link]]
    c = robot.cams[cam]
    z = (Xw @ c["R_cw"].T + c["t_cw"])[:, 2]
    px = robot.project(Xw, cam)
    h, w = mask.shape
    xi, yi = np.round(px).astype(int).T
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h) & (z > 0)
    xi, yi = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)
    same = body[yi, xi] == np.array(robot.body_ids)[link]
    ok = inside & (mask[yi, xi] > 0) & same & (np.abs(depth[yi, xi] - z) < depth_tol)
    return px.astype(np.float32), ok


def pick_points_multi(robot, max_points: int = 150, fill: bool = False):
    """Pick points in every camera's home frame (max_points per camera) and look for each of them in the
    other cameras. Sets them as the robot's points. Returns (first frame per camera, body-local points,
    link per point, per camera: (pixels [P, 2], which points it sees [P]), per camera: its _maps)."""
    robot.reset()
    C = len(robot.cams)
    rgb0 = [robot.render(c).copy() for c in range(C)]
    maps = [_maps(robot, c) for c in range(C)]
    picked = [select_points(robot, rgb0[c], max_points, fill=fill, cam=c)[1:] for c in range(C)]
    local, link = (np.concatenate(a) for a in zip(*picked))
    robot.set_points(local, link)
    return rgb0, local, link, [_seen_by(robot, c, local, link, maps[c]) for c in range(C)], maps


def collect_video_tracks_multi(robot, commands: np.ndarray, tracker: str = "tapir", checkpoint: str | None = None,
                               max_points: int = 150, fps: int = 20, move_s: float = 0.8, hold_s: float = 0.5,
                               average_s: float = 0.3, size: int = 256, chunk: int | None = None, fill: bool = False,
                               sweeps: dict | None = None, zoom_last: int = 0, zoom_fallback: bool = True,
                               keep_session: bool = False):
    """Every camera of the robot films the same run. Returns tracks [C, T, P, 2], visible [C, T, P],
    weight [C, T, P] and stats.

    Points are picked in each camera's home frame (max_points per camera). Every point is then looked
    for in the other cameras: where another camera sees it too, it is tracked there as well, so it can
    be triangulated. In the simulator the match comes from the known geometry; on a real rig it comes
    from matching image features along the epipolar line, which a calibrated rig makes easy.

    zoom_last (TAPIR only, needs sweeps): as in collect_video_tracks, in every camera. The most distal
    link is found from both cameras' tracks; each camera adds up to zoom_last points on it (tracked in
    that camera only) and tracks the link again with a crop that follows it. zoom_fallback keeps the
    first pass where the zoomed pass is unsure.

    keep_session (TAPIR only): keep the video frames in memory and put what retrack_with_model needs
    in stats["session"] (remove it before saving the stats)."""
    C = len(robot.cams)
    rgb0, local, link, query, maps = pick_points_multi(robot, max_points, fill)
    P = len(local)

    per_cmd = int(round(move_s * fps)) + int(round(hold_s * fps))
    settled = [0] + [k * per_cmd for k in range(1, len(commands))]
    n_avg = max(1, int(round(average_s * fps)))
    window = {s: list(range(max(0, s - n_avg + 1), s + 1)) for s in settled}
    window[0] = [0]
    keep_set = {f for w in window.values() for f in w}
    settled_set = set(settled)
    oracle = {}
    trks, outs = [], [dict() for _ in range(C)]
    for c in range(C):
        px_c = query[c][0][query[c][1]]
        trk = TapirTracker(checkpoint, size=size, chunk=chunk) if tracker == "tapir" else LKTracker()
        trk.start(rgb0[c], px_c)
        trks.append(trk)

    def on_frame(i, rgb):
        for c in range(C):
            img = rgb if c == 0 else robot.render(c)
            if tracker == "tapir":
                if i > 0:
                    trks[c].step(img, i, keep=i in keep_set)
            else:
                if i > 0:
                    p, a = trks[c].step(img)
                else:
                    p, a = query[c][0][query[c][1]].copy(), np.ones(int(query[c][1].sum()), bool)
                if i in keep_set:
                    outs[c][i] = (p, a.astype(float))
        if i in settled_set:
            oracle[i] = (robot.data.xpos[robot.body_ids].copy(), robot.data.xmat[robot.body_ids].copy())

    got = run_video(robot, commands, on_frame, fps=fps, move_s=move_s, hold_s=hold_s)
    assert list(got) == settled
    T = len(settled)
    raw = []  # per camera: global point index of each tracker column, and its (frame -> (tracks, conf)) output
    for c in range(C):
        if tracker == "tapir":
            idx, tr, conf = trks[c].finish(release=not (zoom_last or keep_session))
            outs[c] = {f: (tr[j], conf[j]) for j, f in enumerate(idx)}
        raw.append([np.flatnonzero(query[c][1]), outs[c]])

    def assemble(P):
        tracks = np.zeros((C, T, P, 2))
        visible = np.zeros((C, T, P), bool)
        weight = np.zeros((C, T, P))
        for c, (cols, out) in enumerate(raw):
            t_c, v_c, w_c = _settle(out, settled, window)
            tracks[c][:, cols], visible[c][:, cols], weight[c][:, cols] = t_c, v_c, w_c
        return tracks, visible, weight

    tracks, visible, weight = assemble(P)
    n_zoom = 0
    if tracker == "tapir" and zoom_last:
        st = discover(tracks, sweeps, 0, visible=visible, commands=commands, serial=True)
        leaf = max(range(len(st.chains)), key=lambda li: (len(st.chains[li]), -li))
        robot.reset()
        for c in range(C):
            cols, out = raw[c]
            idx = sorted(out)
            tr = np.array([out[f][0] for f in idx])
            conf = np.array([out[f][1] for f in idx])
            d = np.flatnonzero(st.point_link[cols] == leaf)
            if len(d) < 3:
                continue
            mask, body, depth = maps[c]
            pxc = query[c][0][cols]
            near = np.zeros_like(mask)
            for x, y in np.round(pxc[d]).astype(int):
                cv2.circle(near, (int(x), int(y)), 8, 1, -1)
            cand = np.argwhere((mask > 0) & (near > 0))[:, ::-1].astype(np.float32)
            extra = _spread(cand, pxc, zoom_last, 2)
            z_tr, z_cf = trks[c].track_zoomed(np.concatenate([pxc[d], extra]), tr[:, d], conf[:, d])
            sure = (z_cf[:, :len(d)] > 0.5) | (not zoom_fallback)
            tr[:, d] = np.where(sure[..., None], z_tr[:, :len(d)], tr[:, d])
            conf[:, d] = np.where(sure, z_cf[:, :len(d)], conf[:, d])
            tr, conf = np.concatenate([tr, z_tr[:, len(d):]], 1), np.concatenate([conf, z_cf[:, len(d):]], 1)
            if len(extra):
                e_local, e_link = _backproject(robot, extra, body, depth, c)
                cols = np.concatenate([cols, P + np.arange(len(extra))])
                P += len(extra)
                local, link = np.concatenate([local, e_local]), np.concatenate([link, e_link])
                for c2 in range(C):  # keep every camera's pixel list indexed by global point
                    add = extra if c2 == c else np.zeros((len(extra), 2), np.float32)
                    query[c2] = (np.concatenate([query[c2][0], add]), None)
            raw[c] = [cols, {f: (tr[j], conf[j]) for j, f in enumerate(idx)}]
            n_zoom += len(d) + len(extra)
        if not keep_session:
            for c in range(C):
                trks[c].release()
        robot.set_points(local, link)
        tracks, visible, weight = assemble(P)
    stats = dict(points=P, zoomed_points=n_zoom, frames=int(got[-1]) + 1, cameras=C)
    stats.update(_track_stats(robot, raw, tracks, visible, oracle, settled, local, link))
    if keep_session:
        stats["session"] = dict(trks=trks, raw0=[[cols, dict(out)] for cols, out in raw], settled=settled,
                                window=window, oracle=oracle, local=local, link=link,
                                qpx=[query[c][0][raw[c][0]] for c in range(C)], fps=fps, move_s=move_s,
                                hold_s=hold_s)
    return tracks, visible, weight, stats


def _track_stats(robot, raw, tracks, visible, oracle, settled, local, link):
    """Tracking error against the simulator's true point positions (scoring only)."""
    stats, errs = {}, []
    for c in range(len(raw)):
        def proj(pos):
            xpos, xmat = pos
            R = xmat.reshape(-1, 3, 3)[link]
            return robot.project(np.einsum("pij,pj->pi", R, local) + xpos[link], c)

        orc = np.array([proj(oracle[i]) for i in settled])
        e = np.linalg.norm(tracks[c] - orc, axis=-1)[visible[c]]
        errs.append(e)
        stats[f"cam{c}_points"] = int(len(raw[c][0]))
        stats[f"cam{c}_err_median_px"] = float(np.median(e))
    e = np.concatenate(errs)
    stats.update(visible_frac=float(visible.sum() / max(1, sum(len(r[0]) for r in raw) * len(settled))),
                 seen_by_all_cams=int(visible.all(0)[0].sum()),
                 err_median_px=float(np.median(e)), err_p90_px=float(np.percentile(e, 90)))
    return stats


def frame_commands(commands: np.ndarray, frames, fps: int, move_s: float, hold_s: float) -> np.ndarray:
    """The command being executed at each video frame (the same min-jerk path run_video follows)."""
    from ..sim.video import min_jerk

    n_move = int(round(move_s * fps))
    per_cmd = n_move + int(round(hold_s * fps))
    out = []
    for f in frames:
        if f == 0:
            out.append(commands[0])
            continue
        k, i = (f - 1) // per_cmd + 1, (f - 1) % per_cmd
        a = min_jerk(min(1.0, (i + 1) / n_move))
        out.append(commands[k - 1] + a * (commands[k] - commands[k - 1]))
    return np.array(out)


FIRST_PASS_WEIGHT = 0.05  # squared-error weight of a first-pass view next to a stabilized one (about 1.5 against 0.3 px)


def session_from_tracks(robot, commands: np.ndarray, tracks: np.ndarray, visible: np.ndarray, weight: np.ndarray,
                        checkpoint: str | None, size: int = 256, fps: int = 20, move_s: float = 0.8,
                        hold_s: float = 0.5, device: str | None = None) -> dict:
    """What retrack_with_model(stabilize=True) needs, rebuilt from a saved first pass: only the stops are filmed
    again, one frame each. Lets a run go on after the first pass without tracking the whole video again.
    The robot must hold the points of that pass (set_points)."""
    C, T, P, _ = tracks.shape
    per_cmd = int(round(move_s * fps)) + int(round(hold_s * fps))
    settled = [k * per_cmd for k in range(T)]
    robot.reset()
    frames, oracle = [[] for _ in range(C)], {}
    for u, s in zip(commands, settled):
        robot.command(u)
        for c in range(C):
            frames[c].append(robot.render(c).copy())
        oracle[s] = (robot.data.xpos[robot.body_ids].copy(), robot.data.xmat[robot.body_ids].copy())
    trks, raw0, qpx = [], [], []
    for c in range(C):
        cols = np.flatnonzero(visible[c, 0])
        q = tracks[c, 0, cols].astype(np.float32)  # the first frame's track is the picked pixel itself
        trk = TapirTracker(checkpoint, size=size, device=device)
        trk.start(frames[c][0], q)
        trk.frames, trk.index = frames[c], list(settled)
        trks.append(trk)
        qpx.append(q)
        conf = np.where(visible[c], np.maximum(weight[c], 0.51), 0.0)
        raw0.append([cols, {s: (tracks[c, t, cols], conf[t, cols]) for t, s in enumerate(settled)}])
    return dict(trks=trks, raw0=raw0, settled=settled, window={s: [s] for s in settled}, oracle=oracle,
                local=robot.local_pts, link=robot.true_link, qpx=qpx, fps=fps, move_s=move_s, hold_s=hold_s)


def retrack_with_model(robot, session: dict, model, commands: np.ndarray, fallback: bool = True, min_points: int = 3,
                       stabilize: bool = False):
    """One round of model-guided tracking. The fitted model predicts where every point is in every
    kept frame of every camera; each link is then tracked again by TAPIR with a crop that follows that
    prediction (TapirTracker.track_zoomed), so the link fills TAPIR's input. Positions still come from
    the images: the model only chooses where to look. Starts from the first pass each round (no drift
    from round to round); with fallback, the first pass is kept where the zoomed pass is unsure.
    stabilize: each link is instead tracked in a picture that moves and turns with it
    (TapirTracker.track_stabilized), on the last frame of each stop: first close up, then, for the points it
    was unsure of, in a picture 1.6 times wider. Where both are unsure the first pass is kept with weight
    FIRST_PASS_WEIGHT: it is several times less exact, but it holds joints whose links would hardly be seen.
    Returns tracks, visible, weight, stats like collect_video_tracks_multi."""
    S = session
    window = {s: w[-1:] for s, w in S["window"].items()} if stabilize else S["window"]
    wanted = {f for w in window.values() for f in w}
    C = len(S["trks"])
    raw, exacts = [], []
    for c in range(C):
        cols, out = S["raw0"][c]
        idx = sorted(out)
        tr = np.array([out[f][0] for f in idx])
        conf = np.array([out[f][1] for f in idx])
        use = np.array([j for j, f in enumerate(idx) if f in wanted])  # starts with the first frame
        exact = np.zeros(conf.shape, bool)
        U = frame_commands(commands, idx, S["fps"], S["move_s"], S["hold_s"])
        pred = model.predict_pixels(U, cam=c)[:, cols]
        links = model.point_link[cols]
        ok = (links > 0) & np.isfinite(model.X0[cols, 0])
        for L in np.unique(links[ok]):
            d = np.flatnonzero(ok & (links == L))
            if len(d) < min_points:
                continue
            if stabilize:
                a = np.ix_(use, d)
                for wider in (1.6, 1.0):  # the close-up is written last, so it wins where it is sure
                    z_tr, z_cf = S["trks"][c].track_stabilized(S["qpx"][c][d], pred[a], use, wider=wider)
                    sure = z_cf > 0.5
                    tr[a] = np.where(sure[..., None], z_tr, tr[a])
                    conf[a] = np.where(sure, z_cf, conf[a])
                    exact[a] |= sure
                continue
            z_tr, z_cf = S["trks"][c].track_zoomed(S["qpx"][c][d], pred[:, d], np.ones((len(idx), len(d))))
            sure = (z_cf > 0.5) | (not fallback)
            tr[:, d] = np.where(sure[..., None], z_tr, tr[:, d])
            conf[:, d] = np.where(sure, z_cf, conf[:, d])
        raw.append([cols, {f: (tr[j], conf[j]) for j, f in enumerate(idx)}])
        exacts.append(exact[use])
    P = len(S["local"])
    T = len(S["settled"])
    tracks = np.zeros((C, T, P, 2))
    visible = np.zeros((C, T, P), bool)
    weight = np.zeros((C, T, P))
    for c, (cols, out) in enumerate(raw):
        t_c, v_c, w_c = _settle(out, S["settled"], window)
        if stabilize:
            w_c = np.where(v_c, np.where(exacts[c], 1.0, FIRST_PASS_WEIGHT), 0.0)
        tracks[c][:, cols], visible[c][:, cols], weight[c][:, cols] = t_c, v_c, w_c
    stats = _track_stats(robot, raw, tracks, visible, S["oracle"], S["settled"], S["local"], S["link"])
    return tracks, visible, weight, stats
