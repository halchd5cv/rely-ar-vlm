# Real-time fitting dependencies

The application serves these upstream builds and model weights locally.

| Component | Version | Upstream |
| --- | --- | --- |
| Three.js, MIT | 0.164.1 | [npm archive](https://registry.npmjs.org/three/-/three-0.164.1.tgz) · [license](three/LICENSE) |
| MediaPipe Tasks Vision, Apache 2.0 | 0.10.22-rc.20250304 | [npm archive](https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.22-rc.20250304.tgz) · [license](vision/LICENSE) |
| Face Landmarker, float16 | 1 | [Google model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) · [Google model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) |
| Hand Landmarker, float16 | 1 | [Google model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) · [Google documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) |
| Pose Landmarker Lite, float16 | 1 | [Google model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) · [Google model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) |

The packaged model files have these SHA-256 digests.

```text
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  hand_landmarker.task
59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  pose_landmarker_lite.task
```
