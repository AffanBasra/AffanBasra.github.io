"""
Invisibility Cloak + extras (Python + OpenCV)

Install:  pip install opencv-python numpy
Run:      python invisibility_cloak.py

Controls:
  b      capture background (step out of frame, 3s countdown)
  click  click on your cloth to pick its color (works with any solid color)
  m      switch mode: Invisible / Predator / Portal / Thermal
  + / -  color tolerance up / down (if edges look patchy or the cloak leaks)
  r      start / stop recording (saves an .mp4 for LinkedIn)
  h      hide / show the on-screen text
  q      quit
"""

import time
import cv2
import numpy as np

CAM_INDEX = 0
W, H = 1280, 720
MODES = ["INVISIBLE", "PREDATOR", "PORTAL", "THERMAL"]

# ---------------- state ----------------
state = {
    "bg": None,
    "bg_countdown_start": None,
    "bg_frames": [],
    "picked_hsv": None,      # cloak color, set by clicking
    "hue_tol": 12,
    "mode": 0,
    "recording": False,
    "writer": None,
    "show_hud": True,
    "last_frame": None,
}


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and state["last_frame"] is not None:
        frame = state["last_frame"]
        # average a small patch so one noisy pixel does not ruin the pick
        patch = frame[max(0, y - 5):y + 5, max(0, x - 5):x + 5]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        state["picked_hsv"] = np.median(hsv, axis=0).astype(int)
        print("Picked cloak color HSV:", state["picked_hsv"])


# ---------------- mask ----------------
def build_mask(frame):
    """Soft alpha mask (0..1) of where the cloak is."""
    if state["picked_hsv"] is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = (int(c) for c in state["picked_hsv"])
    rng = lambda a, b: cv2.inRange(hsv, np.array(a, np.uint8), np.array(b, np.uint8))
    tol = state["hue_tol"]
    s_lo, v_lo = max(40, s - 90), max(30, v - 100)

    lo_h, hi_h = h - tol, h + tol
    if lo_h < 0:          # hue wraps around (reds)
        m1 = rng((0, s_lo, v_lo), (hi_h, 255, 255))
        m2 = rng((180 + lo_h, s_lo, v_lo), (179, 255, 255))
        mask = m1 | m2
    elif hi_h > 179:
        m1 = rng((lo_h, s_lo, v_lo), (179, 255, 255))
        m2 = rng((0, s_lo, v_lo), (hi_h - 180, 255, 255))
        mask = m1 | m2
    else:
        mask = rng((lo_h, s_lo, v_lo), (hi_h, 255, 255))

    # clean noise, fill holes, then feather edges
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.dilate(mask, k, iterations=1)
    alpha = cv2.GaussianBlur(mask, (0, 0), 4).astype(np.float32) / 255.0
    return alpha


def edge_band(alpha, width=9):
    m = (alpha > 0.5).astype(np.uint8) * 255
    k = np.ones((width, width), np.uint8)
    band = cv2.dilate(m, k) - cv2.erode(m, k)
    return cv2.GaussianBlur(band, (0, 0), 6).astype(np.float32) / 255.0


def blend(base, over, alpha):
    a = alpha[..., None]
    return (base * (1 - a) + over * a).astype(np.uint8)


# ---------------- effects ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def predator(frame, bg, alpha, t):
    """Wavy, glassy distortion like the Predator cloak."""
    dx = 7 * np.sin(yy / 14.0 + t * 5) + 3 * np.sin(xx / 23.0 - t * 3)
    dy = 7 * np.cos(xx / 16.0 + t * 4)
    warped = cv2.remap(bg, xx + dx, yy + dy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT)
    out = blend(frame, warped, alpha).astype(np.float32)
    rim = edge_band(alpha, 5)[..., None]
    out += rim * 70  # faint shimmering outline
    return np.clip(out, 0, 255).astype(np.uint8)


class Starfield:
    """Warp-speed stars shown through the cloak, like a portal."""

    def __init__(self, n=600):
        self.n = n
        self.x = np.random.uniform(-1, 1, n)
        self.y = np.random.uniform(-1, 1, n)
        self.z = np.random.uniform(0.05, 1, n)

    def render(self):
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:] = (40, 8, 20)  # deep purple space
        self.z -= 0.015
        px = (self.x / self.z * W * 0.5 + W / 2).astype(int)
        py = (self.y / self.z * H * 0.5 + H / 2).astype(int)
        dead = (self.z <= 0.02) | (px < 0) | (px >= W) | (py < 0) | (py >= H)
        self.x[dead] = np.random.uniform(-1, 1, dead.sum())
        self.y[dead] = np.random.uniform(-1, 1, dead.sum())
        self.z[dead] = 1.0
        for x, y, z in zip(px[~dead], py[~dead], self.z[~dead]):
            r = max(2, int(5 * (1 - z)))
            c = int(255 * (1 - z * 0.3))
            cv2.circle(canvas, (x, y), r, (255, c, c), -1)
        return cv2.GaussianBlur(canvas, (0, 0), 0.8)


stars = Starfield()


def portal(frame, alpha):
    space = stars.render()
    out = blend(frame, space, alpha).astype(np.float32)
    rim = edge_band(alpha, 13)[..., None]
    glow = np.array([255, 220, 0], np.float32)  # cyan glow (BGR)
    out += rim * glow
    return np.clip(out, 0, 255).astype(np.uint8)


def thermal(frame, bg, alpha):
    """Everyone shows in thermal colors, except the cloak, which is gone."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    heat = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    bg_cold = cv2.applyColorMap(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY) // 3,
                                cv2.COLORMAP_JET)
    return blend(heat, bg_cold, alpha)


# ---------------- HUD ----------------
def hud(img, lines):
    y = 30
    for text in lines:
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        y += 30


def toggle_recording():
    if state["recording"]:
        state["writer"].release()
        state["writer"] = None
        state["recording"] = False
        print("Recording saved.")
    else:
        name = time.strftime("cloak_%Y%m%d_%H%M%S.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        state["writer"] = cv2.VideoWriter(name, fourcc, 20, (W, H))
        state["recording"] = True
        print("Recording to", name)


# ---------------- main loop ----------------
def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    win = "Invisibility Cloak"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not found. Try CAM_INDEX = 1.")
            break
        frame = cv2.resize(cv2.flip(frame, 1), (W, H))
        state["last_frame"] = frame.copy()
        t = time.time() - t0
        out = frame.copy()
        info = []

        # background capture with countdown
        if state["bg_countdown_start"] is not None:
            left = 3 - (time.time() - state["bg_countdown_start"])
            if left > 0:
                cv2.putText(out, str(int(left) + 1), (W // 2 - 40, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
                info.append("Step out of frame!")
            else:
                state["bg_frames"].append(frame.astype(np.float32))
                info.append("Capturing background...")
                if len(state["bg_frames"]) >= 30:
                    state["bg"] = np.mean(state["bg_frames"], axis=0).astype(np.uint8)
                    state["bg_frames"] = []
                    state["bg_countdown_start"] = None
                    print("Background captured.")

        elif state["bg"] is None:
            info.append("Press B to capture background")
        elif state["picked_hsv"] is None:
            info.append("Hold up your cloth and CLICK on it")
        else:
            alpha = build_mask(frame)
            mode = MODES[state["mode"]]
            bg = state["bg"]
            if mode == "INVISIBLE":
                out = blend(frame, bg, alpha)
            elif mode == "PREDATOR":
                out = predator(frame, bg, alpha, t)
            elif mode == "PORTAL":
                out = portal(frame, alpha)
            elif mode == "THERMAL":
                out = thermal(frame, bg, alpha)
            info.append(f"Mode: {mode}  (M to switch)   tol: {state['hue_tol']}")

        if state["recording"]:
            state["writer"].write(out)
            cv2.circle(out, (W - 40, 40), 12, (0, 0, 255), -1)

        if state["show_hud"]:
            hud(out, info)
        cv2.imshow(win, out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            state["bg_countdown_start"] = time.time()
            state["bg_frames"] = []
        elif key == ord("m"):
            state["mode"] = (state["mode"] + 1) % len(MODES)
        elif key in (ord("+"), ord("=")):
            state["hue_tol"] = min(40, state["hue_tol"] + 2)
        elif key == ord("-"):
            state["hue_tol"] = max(4, state["hue_tol"] - 2)
        elif key == ord("r"):
            toggle_recording()
        elif key == ord("h"):
            state["show_hud"] = not state["show_hud"]

    if state["writer"]:
        state["writer"].release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
