import { FilesetResolver, FaceLandmarker, HandLandmarker, PoseLandmarker } from './vendor/vision/vision_bundle.mjs';

const definitions = {
  face: [FaceLandmarker, 'face_landmarker', 'faceLandmarks'],
  hand: [HandLandmarker, 'hand_landmarker', 'landmarks'],
  pose: [PoseLandmarker, 'pose_landmarker_lite', 'landmarks'],
};

export async function loadTracker(kind) {
  const [Landmarker, filename, key] = definitions[kind];
  const wasm = await FilesetResolver.forVisionTasks(new URL('./vendor/vision/wasm', import.meta.url).href);
  const modelAssetPath = new URL('./vendor/models/' + filename + '.task', import.meta.url).href;
  const task = await Landmarker.createFromOptions(wasm, {
    baseOptions: { modelAssetPath, delegate: 'CPU' },
    runningMode: 'VIDEO',
  });
  return {
    detect: (frame, time) => task.detectForVideo(frame, time)[key][0] || [],
    close: () => task.close(),
  };
}
