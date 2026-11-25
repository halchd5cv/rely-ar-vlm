import * as T from './vendor/three/three.module.min.js';
import { FaceLandmarker } from './vendor/vision/vision_bundle.mjs';

const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z);
const mix = (a, b, t) => a.clone().lerp(b, t);
const vec = (a, b) => b.clone().sub(a);
const clamp = T.MathUtils.clamp;
const forward = V(0, 0, 1);
const depthOnly = () => new T.MeshBasicMaterial({ colorWrite: false, side: T.DoubleSide });

function mesh(parent, geometry, material) {
  const object = new T.Mesh(geometry, material);
  object.frustumCulled = false;
  if (!material.colorWrite) object.renderOrder = -10;
  parent.add(object);
  return object;
}

function curve(parent, coordinates, radius, material, closed = false) {
  const path = new T.CatmullRomCurve3(coordinates.map(p => V(...p)), closed);
  return mesh(parent, new T.TubeGeometry(path, closed ? 64 : 24, radius, 8, closed), material);
}

function setFrame(object, position, across, up, size) {
  const x = across.clone().normalize();
  const z = x.clone().cross(up).normalize();
  const y = z.clone().cross(x);
  object.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x, y, z));
  object.position.copy(position);
  object.scale.setScalar(size);
}

// Each cross section has its own position and orientation. Bending a knee
// or twisting the shoulders actually changes the garment's vertices.
function loft(parent, rows, material, frontMap = false) {
  const steps = 32;
  const cols = steps + 1;
  const geometry = new T.BufferGeometry();
  const vertices = new T.BufferAttribute(new Float32Array(rows * cols * 3), 3);
  vertices.setUsage(T.DynamicDrawUsage);
  const uv = [];
  const indices = [];
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const theta = col * 2 * Math.PI / steps;
      uv.push(frontMap ? 0.5 + 0.5 * Math.cos(theta) : col / steps, 1 - row / (rows - 1));
      if (row + 1 < rows && col < steps) {
        const i = row * cols + col;
        indices.push(i, i + 1, i + cols, i + 1, i + cols + 1, i + cols);
      }
    }
  }
  geometry.setAttribute('position', vertices);
  geometry.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
  geometry.setIndex(indices);
  const object = mesh(parent, geometry, material);
  return (sections, across) => {
    sections.forEach(([center, radius, depth], row) => {
      const axis = vec(sections[Math.min(row + 1, rows - 1)][0], sections[Math.max(row - 1, 0)][0]).normalize();
      const x = across ? across.clone() : axis.clone().cross(forward);
      if (x.lengthSq() < 1e-5) x.set(1, 0, 0);
      x.addScaledVector(axis, -x.dot(axis)).normalize();
      const z = x.clone().cross(axis).normalize();
      for (let col = 0; col < cols; col++) {
        const a = col * 2 * Math.PI / steps;
        const dx = radius * Math.cos(a), dz = depth * Math.sin(a);
        vertices.setXYZ(row * cols + col, center.x + x.x * dx + z.x * dz,
          center.y + x.y * dx + z.y * dz, center.z + x.z * dx + z.z * dz);
      }
    });
    vertices.needsUpdate = true;
    geometry.computeVertexNormals();
    object.visible = true;
  };
}

function pointInside([x, y], polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [ax, ay] = polygon[i], [bx, by] = polygon[j];
    if ((ay > y) !== (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax) inside = !inside;
  }
  return inside;
}

// Extrude the measured perimeter and holes to give rigid goods their own profile.
function silhouette(parent, shape, material, single, depth) {
  const paths = (shape.contours || []).filter(c => c.points.length >= 3);
  const area = c => Math.abs(T.ShapeUtils.area(c.points.map(([x, y]) => new T.Vector2(x, y))));
  let shells = paths.filter(c => !c.hole && area(c) > 0.003).sort((a, b) => area(b) - area(a));
  if (single) shells = shells.slice(0, 1);
  if (!shells.length) return false;
  const coords = shells.flatMap(c => c.points);
  const xs = coords.map(p => p[0]), ys = coords.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const scale = single ? 1 / Math.max(0.02, y1 - y0) : 1 / Math.max(0.02, x1 - x0);
  const transform = ([x, y]) => single
    ? new T.Vector2((x - (x0 + x1) / 2) * scale * shape.aspect, -(y - y0) * scale)
    : new T.Vector2((x - (x0 + x1) / 2) * scale, ((y0 + y1) / 2 - y) * scale / shape.aspect);
  for (const shell of shells) {
    const form = new T.Shape(shell.points.map(transform));
    for (const hole of paths.filter(c => c.hole && pointInside(c.points[0], shell.points))) {
      form.holes.push(new T.Path(hole.points.map(transform)));
    }
    const geometry = new T.ExtrudeGeometry(form, { depth, bevelEnabled: true, bevelSize: depth * 0.2, bevelThickness: depth * 0.2, bevelSegments: 2 });
    mesh(parent, geometry, material);
  }
  return true;
}

function faceDepth(parent) {
  const geometry = new T.BufferGeometry();
  const vertices = new T.BufferAttribute(new Float32Array(468 * 3), 3);
  const edges = FaceLandmarker.FACE_LANDMARKS_TESSELATION;
  const triangles = [];
  for (let i = 0; i + 2 < edges.length; i += 3) triangles.push(edges[i].start, edges[i + 1].start, edges[i + 2].start);
  geometry.setAttribute('position', vertices.setUsage(T.DynamicDrawUsage));
  geometry.setIndex(triangles);
  mesh(parent, geometry, depthOnly());
  return pts => {
    for (let i = 0; i < 468; i++) vertices.setXYZ(i, pts[i].x, pts[i].y, pts[i].z);
    vertices.needsUpdate = true;
  };
}

function eyeglassFront(head, product, metal) {
  const shape = product.shape || {};
  const measured = shape.lenses?.length === 2;
  if (shape.frameColor) {
    metal.color.set(shape.frameColor);
    // The detail swatch can show a lens or hinge; the detected rim color is more specific.
    metal.map = null;
  }
  for (let i = 0; i < 2; i++) {
    const side = i ? 1 : -1;
    const lens = measured ? shape.lenses[i] : null;
    const center = side * 0.255;
    let outline;
    if (lens) {
      const xs = lens.points.map(p => p[0]), ys = lens.points.map(p => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const w = Math.max(0.001, x1 - x0), h = Math.max(0.001, y1 - y0);
      const height = clamp(h / (w * shape.aspect) * 0.427, 0.15, 0.47);
      outline = lens.points.map(([x, y]) => [center + ((x - x0) / w - 0.5) * 0.427, (0.5 - (y - y0) / h) * height]);
    } else {
      const height = clamp(0.85 / (shape.aspect || 2.8), 0.19, 0.41);
      // A bounded superellipse gives an optically open frame even in side-view photos.
      outline = Array.from({ length: 32 }, (_, j) => {
        const a = j * Math.PI / 16, x = Math.cos(a), y = Math.sin(a);
        return [center + 0.218 * Math.sign(x) * Math.abs(x) ** 0.71, 0.5 * height * Math.sign(y) * Math.abs(y) ** 0.71];
      });
    }
    curve(head, outline.map(([x, y]) => [x, y, 0]), measured ? 0.017 : 0.0125, metal, true);
    const lensMaterial = new T.MeshPhysicalMaterial({ color: lens?.color || product.secondary || '#74847c',
      transparent: true, opacity: clamp(lens?.opacity ?? 0.19, 0.07, 0.8), roughness: 0.12,
      clearcoat: 0.9, depthWrite: false, side: T.DoubleSide });
    const lensSurface = mesh(head, new T.ShapeGeometry(new T.Shape(outline.map(([x, y]) => new T.Vector2(x, y)))), lensMaterial);
    lensSurface.position.z = -0.005;
    curve(head, [[side * 0.463, 0.045, 0], [side * 0.51, 0.06, -0.075], [side * 0.53, 0.075, -0.44],
      [side * 0.54, 0.07, -0.58], [side * 0.54, 0.015, -0.69]], 0.013, metal);
  }
  curve(head, [[-0.064, 0.032, 0], [0, 0.059, 0.024], [0.064, 0.032, 0]], 0.0135, metal);
}

function faceAccessory(parent, product, metal, trim) {
  const updateMask = faceDepth(parent);
  const head = new T.Group();
  parent.add(head);
  const drops = [];
  const shape = product.shape || {};
  if (product.category === 'glasses') {
    eyeglassFront(head, product, metal);
  } else {
    for (let i = 0; i < 2; i++) {
      const drop = new T.Group();
      head.add(drop);
      drops.push(drop);
      if (!silhouette(drop, shape, metal, true, 0.05)) {
        const hoop = mesh(drop, new T.TorusGeometry(0.4, 0.045, 10, 40), metal);
        hoop.position.y = -0.45;
        hoop.scale.x = clamp(shape.aspect || 0.7, 0.25, 1.4);
      }
      mesh(drop, new T.SphereGeometry(0.072, 12, 8), trim);
    }
  }
  return p => {
    updateMask(p);
    const x = vec(p[33], p[263]);
    const y = vec(p[152], p[10]);
    const z = x.clone().cross(y).normalize();
    if (product.category === 'glasses') {
      const center = mix(p[33], p[263], 0.5);
      // Keep virtual frames in front of prescription glasses the user may still be wearing.
      center.addScaledVector(z, vec(center, p[168]).dot(z) + x.length() * 0.13);
      setFrame(head, center, x, y, p[234].distanceTo(p[454]) * 1.04);
    } else {
      const w = p[234].distanceTo(p[454]);
      [234, 454].forEach((index, i) => {
        const position = p[index].clone().addScaledVector(y.clone().normalize(), -0.115 * w)
          .addScaledVector(x.clone().normalize(), (i ? 1 : -1) * 0.035 * w);
        setFrame(drops[i], position, x, V(0, 1, 0), w * clamp(0.17 / Math.sqrt(shape.aspect || 0.7), 0.12, 0.32));
      });
    }
  };
}

function fingerRing(parent, product, metal) {
  const band = new T.Group();
  parent.add(band);
  const thickness = clamp((product.shape?.widths?.[0] || 0.4) * 0.32, 0.08, 0.24);
  mesh(band, new T.TorusGeometry(1, thickness, 14, 48), metal);
  const masks = Array.from({ length: 4 }, () => loft(parent, 2, depthOnly()));
  return p => {
    const dir = vec(p[13], p[14]).normalize();
    const size = p[9].distanceTo(p[13]) * 0.43;
    const across = vec(p[5], p[17]).normalize();
    const dorsal = across.clone().cross(dir).normalize();
    if (dorsal.z < 0) dorsal.negate();
    setFrame(band, mix(p[13], p[14], 0.36), dir.clone().cross(dorsal), dorsal, size);
    [5, 9, 13, 17].forEach((index, i) => {
      masks[i]([[p[index + 1], size * 0.76, size * 0.75], [p[index], size * 0.88, size * 0.85]]);
    });
  };
}

function necklace(parent, product, metal) {
  const necklace = new T.Group();
  parent.add(necklace);
  const drop = clamp(1 / (product.shape?.aspect || 1.1), 0.35, 1.4) * 0.37;
  curve(necklace, [[-0.23, 0.06, -0.03], [-0.21, 0.015, 0.09], [-0.14, -drop * 0.65, 0.18], [0, -drop, 0.22],
    [0.14, -drop * 0.65, 0.18], [0.21, 0.015, 0.09], [0.23, 0.06, -0.03], [0, 0.12, -0.12]], 0.006, metal, true);
  const neckMask = loft(parent, 2, depthOnly());
  return p => {
    const center = mix(p[11], p[12], 0.5);
    const across = vec(p[12], p[11]);
    const midEar = mix(p[7], p[8], 0.5);
    const up = vec(center, midEar);
    const size = across.length();
    setFrame(necklace, mix(center, midEar, 0.2), across, up, size);
    neckMask([[mix(center, midEar, 0.94), size * 0.14, size * 0.095], [center, size * 0.17, size * 0.09]], across);
  };
}

function shirt(parent, product, cloth, front) {
  const body = loft(parent, 5, front, true);
  const sleeves = [loft(parent, 3, cloth), loft(parent, 3, cloth)];
  const arms = [loft(parent, 2, depthOnly()), loft(parent, 2, depthOnly())];
  const palms = [loft(parent, 2, depthOnly()), loft(parent, 2, depthOnly())];
  const widths = product.shape?.widths || [];
  const hem = clamp((widths[8] || 0.76) / (widths[3] || 0.86), 0.74, 1.3);
  const reach = clamp(0.42 + 0.65 * ((widths[4] || 0.65) - 0.45), 0.34, 0.84);
  return p => {
    const shoulder = mix(p[11], p[12], 0.5), hip = mix(p[23], p[24], 0.5);
    const across = vec(p[12], p[11]), width = across.length();
    body([
      [mix(shoulder, hip, -0.095), width * 0.205, width * 0.16],
      [mix(shoulder, hip, 0.08), width * 0.54, width * 0.22],
      [mix(shoulder, hip, 0.35), width * 0.50, width * 0.27],
      [mix(shoulder, hip, 0.75), width * 0.44, width * 0.24],
      [mix(shoulder, hip, 1.07), width * 0.49 * hem, width * 0.25],
    ], across);
    [0, 1].forEach(i => {
      const s = p[11 + i], e = p[13 + i], w = p[15 + i], hand = p[19 + i];
      sleeves[i]([[mix(s, shoulder, 0.14), width * 0.159, width * 0.178],
        [mix(s, e, reach * 0.48), width * 0.168, width * 0.158], [mix(s, e, reach), width * 0.151, width * 0.14]]);
      arms[i]([[e, width * 0.085, width * 0.081], [w, width * 0.046, width * 0.045]]);
      palms[i]([[w, width * 0.047, width * 0.043], [hand, width * 0.069, width * 0.04]]);
    });
  };
}

function trousers(parent, product, cloth) {
  const pelvis = loft(parent, 3, cloth);
  const legs = [loft(parent, 4, cloth), loft(parent, 4, cloth)];
  const widths = product.shape?.widths || [];
  const cuff = clamp((widths[8] || 0.75) / (widths[2] || 0.95), 0.42, 1.45);
  return p => {
    const across = vec(p[24], p[23]), size = across.length();
    const hip = mix(p[23], p[24], 0.5), knee = mix(p[25], p[26], 0.5);
    pelvis([[mix(hip, knee, -0.24), size * 0.61, size * 0.36], [hip, size * 0.68, size * 0.40],
      [mix(hip, knee, 0.25), size * 0.62, size * 0.34]], across);
    [0, 1].forEach(i => {
      const h = p[23 + i], k = p[25 + i], a = p[27 + i];
      legs[i]([[mix(h, hip, 0.28), size * 0.36, size * 0.35], [mix(h, k, 0.5), size * 0.34, size * 0.32],
        [k, size * 0.26, size * 0.25], [a, size * 0.245 * cuff, size * 0.23 * cuff]]);
    });
  };
}

function footwear(parent, product, cloth, sole) {
  const feet = [];
  const height = clamp(1 / (product.shape?.aspect || 2.15), 0.28, 0.85);
  for (let i = 0; i < 2; i++) {
    const foot = new T.Group();
    parent.add(foot);
    const upper = loft(foot, 5, cloth);
    const bottom = loft(foot, 5, sole);
    const lengths = [-0.19, 0.02, 0.36, 0.76, 1.12];
    const widths = [0.018, 0.17, 0.20, 0.22, 0.025];
    upper(lengths.map((z, j) => [V(0, [0.13, 0.29, 0.28, 0.17, 0.09][j] * height, z), widths[j], [0.03, 0.45, 0.38, 0.20, 0.04][j] * height]), V(1, 0, 0));
    bottom(lengths.map((z, j) => [V(0, -0.045, z), widths[j] * 1.045, 0.054]), V(1, 0, 0));
    feet.push(foot);
  }
  return p => {
    feet.forEach((foot, i) => {
      foot.visible = [27, 29, 31].every(index => p[index + i].visibility >= 0.47);
      if (!foot.visible) return;
      const heel = p[29 + i], toe = p[31 + i];
      const front = vec(heel, toe);
      const up = vec(heel, p[27 + i]);
      const across = up.clone().cross(front);
      setFrame(foot, heel, across, up, front.length());
    });
  };
}

export function makeGarment(product, swatch, frontTexture) {
  const parent = new T.Group();
  const cloth = new T.MeshStandardMaterial({ color: swatch ? 0xffffff : product.color, map: swatch, roughness: 0.89, side: T.DoubleSide });
  const front = frontTexture ? new T.MeshStandardMaterial({ color: 0xffffff, map: frontTexture, roughness: 0.89, side: T.DoubleSide }) : cloth;
  const metal = new T.MeshStandardMaterial({ color: swatch ? 0xffffff : product.color, map: swatch, metalness: 0.28, roughness: 0.32, side: T.DoubleSide });
  const trim = new T.MeshStandardMaterial({ color: product.secondary || product.color, metalness: 0.21, roughness: 0.4, side: T.DoubleSide });
  const functions = { glasses: faceAccessory, earrings: faceAccessory, ring: fingerRing, necklace, top: shirt, pants: trousers, shoe: footwear };
  const category = product.category;
  const update = functions[category](parent, product, ['top', 'pants', 'shoe'].includes(category) ? cloth : metal, category === 'top' ? front : trim);
  return { object: parent, update, materials: [cloth, front, metal, trim] };
}
