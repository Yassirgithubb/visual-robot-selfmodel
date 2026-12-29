# Principles (draft, waiting for approval)

In priority order. When two conflict, the higher one wins.

### 1. Only video and commands
**Rule:** when a shortcut uses information a real setup wouldn't have, reject it, even if it raises accuracy.
**Why:** the whole point is learning a robot from cameras and the commands we send. Simulator truth is for scoring only.
**Rejects:** feeding the true link of each point, true depth or the true camera focal length into the fit as if measured.

### 2. A result counts only if it would survive real cameras
**Rule:** when clean-render accuracy and realistic-footage accuracy disagree, trust the realistic one, and test features under realistic footage before calling them done.
**Why:** clean renders hid a tripled tracking error. Settings that can't happen in reality (black and white cameras) aren't tested.
**Rejects:** tuning a feature on clean renders only and reporting that pass rate as the result.

### 3. Change how the robot moves before making the model more complex
**Rule:** when tracking or identification struggles, first try cheaper motion: one joint at a time, slower moves, better poses. Add model complexity only after that.
**Why:** we choose the commands, so better motion is free, while extra model parts add new ways to fail.
**Rejects:** using footage where all joints move at once, or adding a coupled-motion solver, while one-joint sweeps would do.

### 4. Judge by true geometry, not by how well the video is explained
**Rule:** when a lower pixel error and a better axis error disagree, follow the axis error, and never keep a change only because pixel error fell.
**Why:** on the real-robot runs, extra rounds that lowered held-out pixel error made axes worse on 4 of 7 arms.
**Rejects:** keeping an iteration round because held-out error dropped while the joint axes got worse.

### 5. Cheapest hardware that works
**Rule:** when better accuracy needs more expensive hardware, prefer the cheaper setup plus more compute or more motion, unless the user decides otherwise.
**Why:** the user's goal is the cheapest possible system: two webcams and one consumer GPU.
**Rejects:** adding a depth camera, motion-capture markers, or a third camera as the default fix.
