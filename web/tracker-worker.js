// A classic worker lets MediaPipe load its WASM companion with importScripts.
let tracker;
self.onmessage = async ({ data }) => {
  try {
    if (data.kind) {
      const { loadTracker } = await import('./tracker.js');
      tracker = await loadTracker(data.kind);
      self.postMessage({ ready: true });
    } else {
      self.postMessage({ points: tracker.detect(data.frame, data.time) });
    }
  } catch (error) {
    self.postMessage({ error: String(error.message || error) });
  } finally {
    data.frame?.close();
  }
};
