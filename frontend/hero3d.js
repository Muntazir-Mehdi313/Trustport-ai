// Home hero: a microscopic bloodstream (red blood cells, rod-shaped bacteria, plasma particles).
// Loaded lazily by app.js. Pauses off-screen and in background tabs; with reduced motion it renders one still frame.
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js';

const FOG = 0x3a0e0d;
let rand = 11;
const rnd = (a = 0, b = 1) => { rand = (rand * 16807) % 2147483647; return a + (b - a) * (rand / 2147483647); };

function cellGeometry() {  // biconcave disc: Evans-Fung profile, revolved
  const pts = [], N = 36, z = (x) => 0.5 * Math.sqrt(Math.max(0, 1 - x * x)) * (0.207 + 2.003 * x * x - 1.123 * x ** 4);
  for (let i = 0; i <= N; i++) { const x = Math.sin((i / N) * Math.PI / 2); pts.push(new THREE.Vector2(x, z(x))); }
  for (let i = N; i >= 0; i--) { const x = Math.sin((i / N) * Math.PI / 2); pts.push(new THREE.Vector2(x, -z(x))); }
  const g = new THREE.LatheGeometry(pts, 48);
  g.computeVertexNormals();
  return g;
}

export function start(box, { reduced = false } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.domElement.setAttribute('aria-hidden', 'true');
  box.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(FOG, 0.075);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 60);
  camera.position.set(0, 0, 9);

  scene.add(new THREE.HemisphereLight(0xffd8cc, 0x1a0204, 1.1));
  const key = new THREE.DirectionalLight(0xfff0e6, 2.4); key.position.set(3, 5, 6); scene.add(key);
  const rim = new THREE.PointLight(0xff7050, 40, 25); rim.position.set(-4, -2, 3); scene.add(rim);

  // red blood cells
  const cellMat = new THREE.MeshPhysicalMaterial({ color: 0xb01e1a, roughness: 0.42, sheen: 1, sheenColor: new THREE.Color(0xff8a78), sheenRoughness: 0.5, clearcoat: 0.25, clearcoatRoughness: 0.6, emissive: 0x2a0202 });
  const CELLS = 130, cells = new THREE.InstancedMesh(cellGeometry(), cellMat, CELLS);
  const state = Array.from({ length: CELLS }, () => ({
    p: new THREE.Vector3(rnd(-9, 9), rnd(-4.5, 4.5), rnd(-10, 3)), s: rnd(0.42, 0.62),
    r: new THREE.Euler(rnd(0, 6.3), rnd(0, 6.3), rnd(0, 6.3)), w: new THREE.Vector3(rnd(-0.4, 0.4), rnd(-0.4, 0.4), rnd(-0.3, 0.3)),
    v: rnd(0.35, 0.75), ph: rnd(0, 6.3),
  }));
  scene.add(cells);

  // rod-shaped bacteria (stylised, muted)
  const bugMat = new THREE.MeshPhysicalMaterial({ color: 0x6f9e8f, roughness: 0.55, sheen: 0.6, sheenColor: new THREE.Color(0xbfe8d8), emissive: 0x0a201a });
  const BUGS = 16, bugs = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.085, 0.42, 6, 14), bugMat, BUGS);
  const bstate = Array.from({ length: BUGS }, () => ({
    p: new THREE.Vector3(rnd(-9, 9), rnd(-3.5, 3.5), rnd(-7, 2)), r: new THREE.Euler(rnd(0, 6.3), rnd(0, 6.3), rnd(0, 6.3)),
    w: new THREE.Vector3(rnd(-0.8, 0.8), rnd(-0.8, 0.8), rnd(-0.8, 0.8)), v: rnd(0.25, 0.5), ph: rnd(0, 6.3),
  }));
  scene.add(bugs);

  // plasma particles
  const P = 700, pos = new Float32Array(P * 3);
  for (let i = 0; i < P; i++) { pos[i * 3] = rnd(-10, 10); pos[i * 3 + 1] = rnd(-6, 6); pos[i * 3 + 2] = rnd(-12, 4); }
  const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const dust = new THREE.Points(pg, new THREE.PointsMaterial({ color: 0xffc4b2, size: 0.035, transparent: true, opacity: 0.45, depthWrite: false, blending: THREE.AdditiveBlending }));
  scene.add(dust);

  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new THREE.Vector3();
  function place(t, dt) {
    state.forEach((c, i) => {
      c.p.x += c.v * dt; if (c.p.x > 9.5) c.p.x = -9.5;
      c.p.y += Math.sin(t * 0.5 + c.ph) * 0.12 * dt;
      c.r.x += c.w.x * dt; c.r.y += c.w.y * dt; c.r.z += c.w.z * dt;
      q.setFromEuler(c.r); sc.set(c.s, c.s, c.s);
      cells.setMatrixAt(i, m.compose(c.p, q, sc));
    });
    cells.instanceMatrix.needsUpdate = true;
    bstate.forEach((b, i) => {
      b.p.x += b.v * dt; if (b.p.x > 9.5) b.p.x = -9.5;
      b.p.y += Math.sin(t * 1.3 + b.ph) * 0.18 * dt;
      b.r.x += b.w.x * dt; b.r.y += b.w.y * dt; b.r.z += b.w.z * dt;
      q.setFromEuler(b.r); sc.set(1, 1 + 0.06 * Math.sin(t * 2 + b.ph), 1);
      bugs.setMatrixAt(i, m.compose(b.p, q, sc));
    });
    bugs.instanceMatrix.needsUpdate = true;
    const a = pg.attributes.position.array;
    for (let i = 0; i < P; i++) { a[i * 3] += 0.55 * dt; if (a[i * 3] > 10) a[i * 3] = -10; }
    pg.attributes.position.needsUpdate = true;
    camera.position.set(Math.sin(t * 0.07) * 0.9, Math.sin(t * 0.05) * 0.5, 9 + Math.sin(t * 0.04) * 0.9);
    camera.lookAt(0, 0, -2);
  }

  function resize() {
    const w = box.clientWidth, h = box.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize); ro.observe(box); resize();

  let visible = true, raf = 0, last = performance.now(), t = 0;
  const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible && !reduced) loop(); });
  io.observe(box);
  function dispose() {
    cancelAnimationFrame(raf); ro.disconnect(); io.disconnect();
    renderer.dispose(); cells.geometry.dispose(); bugs.geometry.dispose(); pg.dispose();
  }
  function frame(now) {
    if (!box.isConnected) return dispose();
    const dt = Math.min((now - last) / 1000, 0.05); last = now; t += dt;
    place(t, dt);
    renderer.render(scene, camera);
  }
  function loop() {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(function tick(now) {
      frame(now);
      if (visible && !document.hidden && box.isConnected) raf = requestAnimationFrame(tick);
    });
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden && visible && !reduced) { last = performance.now(); loop(); } });

  place(12, 0); renderer.render(scene, camera);  // first still frame
  box.classList.add('is-live');
  if (!reduced) loop();
}
