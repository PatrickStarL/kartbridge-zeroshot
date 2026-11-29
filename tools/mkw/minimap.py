"""Drive Mario Kart Wii by its minimap: a hand-written baseline that reads only the frame and only works in this game.

The baseline is MinimapPlanner (drive.py --controller minimap_graph). It routes on a graph of the minimap's track;
until that map has settled, and whenever no route is found, it steers like MinimapDriver, which aims at the track on
rings around the icon. MinimapDriver alone is not a baseline of this branch.

The minimap sits at the right of the screen, north up, and does not turn. It shows the track as a light, translucent
band with a thin darker border, our kart as a red-capped icon, and the way the kart faces as a yellow cone beside the
icon. The minimap already is the whole track, so nothing is stored: the controller finds the icon, reads the
heading from the cone, and steers towards the track ahead, as pure pursuit does on the true road.

1. The track: a white top-hat of the grey image (bright structures narrower than the band's width and a margin)
   that is also unsaturated, or less saturated than the ground around it. One frame is noisy where the ground is bright, so the mask is averaged over the
   decisions so far: the minimap stays still while the ground behind it moves.
2. The icon: the largest red blob with skin-coloured pixels around it, in the minimap's part of the screen.
3. The heading: the way the icon has moved over the last MOTION decisions, when it has moved far enough; else
   the direction of the yellow pixels around the icon (the cone), from a histogram of their angles. The cone alone
   is lost on yellow ground (sand), where it differs from the ground by a few degrees of hue.
4. The target: the track pixels on a ring around the icon, beyond the cone, which hides the track under it; of the
   arcs where the ring crosses the track, the one closest to the heading, within AHEAD degrees. The innermost of
   the rings (LOOKAHEAD) that has such an arc is used; with none, the kart drives straight. The steering level follows the angle
   between heading and target (THRESHOLDS), positive to the right, as the steering levels of the pipeline.

What it cannot see: where on the road the kart is (the band is a few pixels wide), and which way round the lap
goes (it follows the track in the way the kart faces, so once turned round it drives on backwards).

MinimapPlanner locates the icon, builds a one-way graph of the track and routes on it, each step a library call:
1. Locating the icon: OpenCV template matching of the icon's own picture, taken from the first frames by the colour
   rule above, with a round mask (cv2.TM_CCORR_NORMED), in a window round the last place, and over the whole
   minimap when the match is weak. In a time trial the minimap is always on screen, so no detector is trained.
2. The map: the pixels that looked like the band in more than MAP_SHARE of the frames so far (the fast average
   above is patchy on grey ground), not counted near the icon, where the cone hides the track; closed
   (cv2.morphologyEx) and thinned to its centreline by skimage.morphology.skeletonize.
3. The graph: networkx, a node per centreline pixel, named by its (x, y) so that names hold when the map is redrawn,
   8-neighbours joined by edges of their length; the component under the icon kept.
4. One way: the nodes the kart has just come along (the last TRAIL) are taken out, so a route can only go forward;
   before there is a trail, the nodes behind the heading. Turned round, the trail lies ahead and the route turns it
   back the way the race goes.
5. The route: networkx.single_source_dijkstra_path_length with a cutoff of AHEAD_PIXELS lists the nodes that far
   along the track; the goal is the one that turns least from the heading (a fork); networkx.astar_path, with the
   straight-line distance as its heuristic, gives the path to it.
6. The steering: pure pursuit on the path, at its first node farther than PURSUIT icon radii (past the cone), the
   levels as for the ring. The map needs a few seconds of driving to settle (MAP_AFTER decisions); until then, and
   whenever no route is found, the ring controller steers.
"""
import cv2
import numpy as np

REGION = (0.58, 0.25)     # the minimap lies right of this share of the width and below this share of the height
LOOKAHEAD = (3.4, 4.6, 6.)   # radii of the rings, in icon radii; the cone covers the track out to about 2.4
AHEAD = 75.               # degrees either side of the heading where a target may lie
THRESHOLDS = (9., 28.)    # degrees: straight below the first, the small level below the second, else full lock
MEMORY = 0.85             # weight of the past in the averaged track mask
MOTION = (4, 0.3)         # decisions, and icon radii the icon must have moved in them, for the heading by motion


def region(frame):
    height, width = frame.shape[:2]
    top, left = int(REGION[1] * height), int(REGION[0] * width)
    return frame[top:, left:], (left, top)


def track_mask(rgb):
    """Pixels that look like the minimap's band in one frame: bright, narrow and unsaturated."""
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    hat = cv2.morphologyEx(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.MORPH_TOPHAT, disc)
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    # The band is grey and translucent: over a colourful ground it is less saturated than the ground around it.
    dip = cv2.morphologyEx(saturation, cv2.MORPH_BLACKHAT, disc)
    return ((hat > 18) & ((saturation < 70) | (dip > 25))).astype(np.float32)


def find_icon(rgb, last=None, mask=None):
    """(x, y, radius) of our kart's icon in the region, or None. Candidates are compact red blobs (the cap) with
    skin-coloured pixels below them (the face); one near the last position and on the track is preferred."""
    r, g, b = (rgb[..., k].astype(np.int16) for k in range(3))
    red = ((r > 170) & (g < 80) & (b < 80)).astype(np.uint8)
    count, _, stats, centres = cv2.connectedComponentsWithStats(red)
    skin = (r > 200) & (g > 140) & (g < 215) & (b > 90) & (b < 185)
    best, best_score = None, 0.
    for k in range(1, count):
        area, width, height = stats[k, cv2.CC_STAT_AREA], stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        if not 30 <= area <= 500 or area < 0.4 * width * height or not 0.5 < width / max(height, 1) < 3.:
            continue
        x, y = centres[k]
        radius = 0.55 * width
        x0, x1 = int(max(x - radius, 0)), int(min(x + radius, rgb.shape[1]))
        y0, y1 = int(max(y, 0)), int(min(y + 1.6 * radius, rgb.shape[0]))
        face = skin[y0:y1, x0:x1].sum()
        if face < 12:
            continue
        score = float(face)
        if last is not None and np.hypot(x - last[0], y - last[1]) < 4 * last[2]:
            score *= 4
        if mask is not None:
            ring = mask[int(max(y - 2 * radius, 0)):int(y + 2.5 * radius), int(max(x - 2 * radius, 0)):int(x + 2 * radius)]
            score *= 1 + 2 * float((ring > 0.5).mean())
        if score > best_score:
            best, best_score = (float(x), float(y) + 0.45 * radius, float(radius)), score
    return best


def near_track(mask, icon):
    """The averaged track mask, kept only where it is connected to the track under the icon."""
    binary = (mask > 0.5).astype(np.uint8)
    count, labels = cv2.connectedComponents(binary)
    if count <= 2:
        return binary
    x, y, radius = icon
    disc = np.zeros_like(binary)
    cv2.circle(disc, (int(x), int(y)), int(1.8 * radius), 1, -1)
    keep = np.unique(labels[(disc > 0) & (binary > 0)])
    keep = keep[keep > 0]
    return np.isin(labels, keep).astype(np.uint8) if len(keep) else binary


def find_heading(rgb, icon, last=None):
    """The angle (radians, image axes: x right, y down) of the yellow cone around the icon, or None. Yellow on the
    ground near the icon can outweigh the cone; with the last heading, directions near it count three times."""
    x, y, radius = icon
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = (hsv[..., 0] >= 18) & (hsv[..., 0] <= 36) & (hsv[..., 1] > 110) & (hsv[..., 2] > 170)
    rows, cols = np.nonzero(yellow)
    distance = np.hypot(cols - x, rows - y)
    near = (distance > 0.9 * radius) & (distance < 2.4 * radius)
    if near.sum() < 6:
        return None
    angles = np.arctan2(rows[near] - y, cols[near] - x)
    histogram, edges = np.histogram(angles, bins=36, range=(-np.pi, np.pi))
    if last is not None:
        centres = edges[:-1] + np.pi / 36
        histogram = histogram * (1 + 2 * np.exp(-(np.angle(np.exp(1j * (centres - last))) / np.radians(45)) ** 2))
    smooth = np.convolve(np.concatenate([histogram[-2:], histogram, histogram[:2]]), np.ones(5), 'valid')
    peak = int(np.argmax(smooth))
    window = (np.abs(np.angle(np.exp(1j * (angles - (edges[peak] + np.pi / 36))))) < np.radians(30))
    return float(np.angle(np.exp(1j * angles[window]).mean()))


def find_target(mask, icon, heading):
    """The angle of the track ahead on the innermost ring that crosses it near the heading, or None."""
    for factor in LOOKAHEAD:
        target = on_ring(mask, icon, heading, factor * icon[2])
        if target is not None:
            return target
    return None


def on_ring(mask, icon, heading, ring):
    x, y, _ = icon
    angles = np.linspace(-np.pi, np.pi, 180, endpoint=False)
    xs = np.clip(np.round(x + ring * np.cos(angles)).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(y + ring * np.sin(angles)).astype(int), 0, mask.shape[0] - 1)
    on = mask[ys, xs] > 0.5
    if not on.any() or on.all():
        return None
    # Arcs of consecutive samples on the track, round the ring.
    start = int(np.argmin(on))
    order = np.roll(np.arange(len(on)), -start)
    arcs, current = [], []
    for k in order:
        if on[k]:
            current.append(angles[k])
        elif current:
            arcs.append(current)
            current = []
    if current:
        arcs.append(current)
    best, best_gap = None, np.radians(AHEAD)
    for arc in arcs:
        centre = float(np.angle(np.exp(1j * np.array(arc)).mean()))
        gap = abs(np.angle(np.exp(1j * (centre - heading))))
        if gap < best_gap:
            best, best_gap = centre, gap
    return best


TRAIL = 40                # nodes the kart came along that are taken out of the route search
AHEAD_PIXELS = 90.        # how far along the centreline the route goes
PURSUIT = 3.0             # icon radii from the icon to the point on the path that is steered at
MAP_AFTER = 30            # decisions of driving before the map is trusted
MAP_SHARE = 0.3           # a pixel is on the map if it looked like the band in more than this share of the frames
MATCH = (40, 0.80)        # pixels of the local search window round the last place; the weakest match kept there


def centreline_graph(track, icon):
    """networkx graph of the band's centreline (skimage skeletonize), the component nearest the icon."""
    import networkx as nx
    from skimage.morphology import skeletonize
    closed = cv2.morphologyEx(track.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    skeleton = skeletonize(closed > 0)
    ys, xs = np.nonzero(skeleton)
    graph = nx.Graph()
    graph.add_nodes_from(zip(xs.tolist(), ys.tolist()))
    on = set(graph.nodes)
    for dx, dy, length in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
        graph.add_weighted_edges_from(((x, y), (x + dx, y + dy), length) for x, y in on if (x + dx, y + dy) in on)
    if graph.number_of_nodes() == 0:
        return graph
    nodes = np.array(list(graph.nodes), dtype=np.float32)
    nearest = tuple(int(v) for v in nodes[np.argmin(np.hypot(nodes[:, 0] - icon[0], nodes[:, 1] - icon[1]))])
    return graph.subgraph(nx.node_connected_component(graph, nearest)).copy()


class IconTracker:
    """The icon by template matching: a local window round its last place, the whole minimap when lost."""

    def __init__(self):
        self.template, self.mask, self.last = None, None, None

    def __call__(self, rgb, colour_guess):
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if self.template is None:
            if colour_guess is None:
                return None
            x, y, radius = colour_guess
            half = int(round(1.3 * radius))
            x0, y0 = int(x) - half, int(y) - half
            if x0 < 0 or y0 < 0 or x0 + 2 * half > grey.shape[1] or y0 + 2 * half > grey.shape[0]:
                return colour_guess
            self.template = grey[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
            self.mask = np.zeros_like(self.template)
            cv2.circle(self.mask, (half, half), int(1.05 * radius), 255, -1)
            self.radius, self.last = radius, colour_guess
            return colour_guess
        size = self.template.shape[0]
        best = None
        if self.last is not None:   # the local window first
            lx, ly = int(self.last[0]) - size // 2 - MATCH[0], int(self.last[1]) - size // 2 - MATCH[0]
            lx, ly = max(lx, 0), max(ly, 0)
            window = grey[ly:ly + size + 2 * MATCH[0], lx:lx + size + 2 * MATCH[0]]
            if window.shape[0] >= size and window.shape[1] >= size:
                scores = cv2.matchTemplate(window, self.template, cv2.TM_CCORR_NORMED, mask=self.mask)
                _, peak, _, (px, py) = cv2.minMaxLoc(scores)
                if peak >= MATCH[1]:
                    best = (lx + px + size / 2, ly + py + size / 2, peak)
        if best is None:            # lost: the whole minimap
            scores = cv2.matchTemplate(grey, self.template, cv2.TM_CCORR_NORMED, mask=self.mask)
            _, peak, _, (px, py) = cv2.minMaxLoc(scores)
            if peak >= MATCH[1]:
                best = (px + size / 2, py + size / 2, peak)
        if best is None:
            return None
        self.last = (float(best[0]), float(best[1]), self.radius)
        return self.last


class MinimapDriver:
    """act(observation, state, frame) for tools/mkw/drive.py: reads the full frame only."""

    def __init__(self, steering):
        self.levels = np.asarray(steering)
        self.reset()

    def reset(self):
        self.mask, self.last, self.icon, self.heading = None, None, None, None
        self.path = []
        self.seen = {'decisions': 0, 'no_icon': 0, 'no_heading': 0, 'no_target': 0}

    def level(self, angle):
        """The index of the steering level for a turn of this many degrees (positive to the right)."""
        size = abs(angle)
        magnitude = 0. if size < THRESHOLDS[0] else 0.4 if size < THRESHOLDS[1] else 1.
        return int(np.argmin(np.abs(self.levels - np.sign(angle) * magnitude * np.abs(self.levels).max())))

    def look(self, frame):
        """What the controller sees in one frame: (track mask, icon, heading, target)."""
        rgb, _ = region(frame)
        current = track_mask(rgb)
        self.mask = current if self.mask is None else MEMORY * self.mask + (1 - MEMORY) * current
        icon = find_icon(rgb, self.icon, self.mask)
        heading = None
        if icon:
            self.path = (self.path + [icon[:2]])[-(MOTION[0] + 1):]
            moved = np.subtract(self.path[-1], self.path[0])
            if len(self.path) > MOTION[0] and np.hypot(*moved) > MOTION[1] * icon[2]:
                heading = float(np.arctan2(moved[1], moved[0]))
            else:
                heading = find_heading(rgb, icon, self.heading)
        track = near_track(self.mask, icon) if icon else self.mask
        target = find_target(track, icon, heading) if heading is not None else None
        self.icon = icon or self.icon
        self.heading = heading if heading is not None else self.heading
        return track, icon, heading, target

    def __call__(self, observation, state=None, frame=None):
        self.seen['decisions'] += 1
        _, icon, heading, target = self.look(frame)
        if icon is None or heading is None or target is None:
            key = 'no_icon' if icon is None else 'no_heading' if heading is None else 'no_target'
            self.seen[key] += 1
            return self.level(0.)
        self.last = self.level(np.degrees(np.angle(np.exp(1j * (target - heading)))))
        return self.last


class MinimapPlanner(MinimapDriver):
    """The minimap as a one-way graph: template matching for the icon, A* along the centreline, pure pursuit."""

    def reset(self):
        super().reset()
        self.tracker, self.graph, self.trail, self.plan, self.since = IconTracker(), None, [], [], 99
        self.count, self.counted = None, None
        self.seen.update({'ring': 0, 'graph': 0})

    def look(self, frame):
        rgb, _ = region(frame)
        current = track_mask(rgb)
        icon = self.tracker(rgb, find_icon(rgb, self.icon, self.mask) if self.tracker.template is None else None)
        self.mask = current if self.mask is None else MEMORY * self.mask + (1 - MEMORY) * current
        if self.count is None:
            self.count, self.counted = np.zeros_like(current), np.zeros_like(current)
        visible = np.ones(current.shape, bool)
        if icon:   # the icon and its cone hide the track: those pixels are not counted
            yy, xx = np.ogrid[:current.shape[0], :current.shape[1]]
            visible = np.hypot(xx - icon[0], yy - icon[1]) >= 2.6 * icon[2]
        self.count += current * visible
        self.counted += visible
        heading = None
        if icon:
            self.path = (self.path + [icon[:2]])[-(MOTION[0] + 1):]
            moved = np.subtract(self.path[-1], self.path[0])
            if len(self.path) > MOTION[0] and np.hypot(*moved) > MOTION[1] * icon[2]:
                heading = float(np.arctan2(moved[1], moved[0]))
            else:
                heading = find_heading(rgb, icon, self.heading)
        self.icon = icon or self.icon
        self.heading = heading if heading is not None else self.heading
        self.since += 1
        if icon and self.seen['decisions'] >= MAP_AFTER and self.since >= 10:
            share = self.count / np.maximum(self.counted, 1)
            graph = centreline_graph(near_track((share > MAP_SHARE).astype(np.float32), icon), icon)
            if graph.number_of_nodes():
                self.graph, self.since = graph, 0
        return rgb, icon, heading

    def route(self, icon, heading):
        """The path ahead along the centreline, as (x, y) rows, or None."""
        import networkx as nx
        x, y, radius = icon
        nodes = np.array(list(self.graph.nodes), dtype=np.float32)
        gaps = np.hypot(nodes[:, 0] - x, nodes[:, 1] - y)
        if gaps.min() > 3 * radius:
            return None
        node = tuple(int(v) for v in nodes[np.argmin(gaps)])
        if not self.trail or self.trail[-1] != node:
            self.trail = (self.trail + [node])[-TRAIL:]
        blocked = set(self.trail[:-1])
        if len(self.trail) < 3:   # no trail yet: what lies behind the heading is out
            bearing = np.arctan2(nodes[:, 1] - y, nodes[:, 0] - x)
            behind = (gaps < 4 * radius) & (np.abs(np.angle(np.exp(1j * (bearing - heading)))) > np.radians(100))
            blocked |= {tuple(int(v) for v in n) for n in nodes[behind]}
        blocked.discard(node)
        ahead = self.graph.subgraph(n for n in self.graph.nodes if n not in blocked)
        reach = nx.single_source_dijkstra_path_length(ahead, node, cutoff=AHEAD_PIXELS)
        if len(reach) < 2:
            return None
        far_enough = [n for n, d in reach.items() if d >= AHEAD_PIXELS - 3] or [max(reach, key=reach.get)]
        goal = min(far_enough, key=lambda n: abs(np.angle(np.exp(1j * (np.arctan2(n[1] - y, n[0] - x) - heading)))))
        path = nx.astar_path(ahead, node, goal, heuristic=lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1])),
                             weight='weight')
        self.plan = path
        return np.array(path, dtype=np.float32)

    def __call__(self, observation, state=None, frame=None):
        self.seen['decisions'] += 1
        rgb, icon, heading = self.look(frame)
        moving = len(self.path) > MOTION[0] and icon is not None and \
            np.hypot(*np.subtract(self.path[-1], self.path[0])) > MOTION[1] * icon[2]
        if not moving and self.seen['decisions'] < 20:
            # Every race starts facing the right way: straight on until the icon's motion gives the heading.
            return self.level(0.)
        path = self.route(icon, heading) if icon and heading is not None and self.graph is not None else None
        if path is None or len(path) < 2:
            # The ring controller, on the same mask and heading, until the map has settled or when no route is found.
            self.seen['ring'] += 1
            if icon is None or heading is None:
                return self.level(0.)
            target = find_target(near_track(self.mask, icon), icon, heading)
            return self.level(np.degrees(np.angle(np.exp(1j * (target - heading))))) if target is not None else self.level(0.)
        self.seen['graph'] += 1
        x, y, radius = icon
        far = np.hypot(path[:, 0] - x, path[:, 1] - y) > PURSUIT * radius
        aim = path[int(np.argmax(far))] if far.any() else path[-1]
        angle = np.degrees(np.angle(np.exp(1j * (np.arctan2(aim[1] - y, aim[0] - x) - heading))))
        self.last = self.level(angle)
        return self.last
