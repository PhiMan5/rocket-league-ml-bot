// 3D view of the live training match (three.js, vendored in /static/vendor/three).
// Game coordinates (x side, y goal-to-goal, z up) map to three.js as (x, z, y).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const TEAM = [0x338ced, 0xe76624];
const BALL_R = 92.75;
const CEILING = 2044;
const G = (x, y, z) => new THREE.Vector3(x, z, y);

function arenaOutline(X = 4096, Y = 5120, c = 1152) {
  return [[-X + c, -Y], [X - c, -Y], [X, -Y + c], [X, Y - c], [X - c, Y], [-X + c, Y], [-X, Y - c], [-X, -Y + c]];
}

function makeCar(team) {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: TEAM[team], roughness: 0.5, metalness: 0.1 });
  // body: local +X = nose, +Y = roof
  const body = new THREE.Mesh(new THREE.BoxGeometry(118, 30, 84), mat);
  body.position.y = 15;
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(55, 22, 70), new THREE.MeshStandardMaterial({ color: 0x222222, roughness: 0.3 }));
  cabin.position.set(-12, 40, 0);
  const nose = new THREE.Mesh(new THREE.BoxGeometry(6, 10, 60), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  nose.position.set(60, 18, 0);
  g.add(body, cabin, nose);
  const wheelGeo = new THREE.CylinderGeometry(18, 18, 12, 12);
  wheelGeo.rotateX(Math.PI / 2);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111111 });
  for (const [x, z] of [[38, 42], [38, -42], [-38, 42], [-38, -42]]) {
    const w = new THREE.Mesh(wheelGeo, wheelMat); w.position.set(x, 4, z); g.add(w);
  }
  return g;
}

export function createField3D(container) {
  // Kept deliberately cheap: training shares this GPU.
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "low-power" });
  renderer.setPixelRatio(1);
  renderer.setClearColor(0x161616);
  container.appendChild(renderer.domElement);
  renderer.domElement.style.display = "block";

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x161616, 9000, 20000);
  const camera = new THREE.PerspectiveCamera(55, 2, 10, 40000);
  camera.position.set(-6800, 4800, 0);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0, 0);
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.enableDamping = true;

  scene.add(new THREE.HemisphereLight(0xffffff, 0x333333, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(2000, 6000, -3000);
  scene.add(sun);

  // floor
  const shape = new THREE.Shape(arenaOutline().map(([x, y]) => new THREE.Vector2(x, y)));
  const floor = new THREE.Mesh(new THREE.ShapeGeometry(shape), new THREE.MeshStandardMaterial({ color: 0x1f2a22, roughness: 0.9, side: THREE.DoubleSide }));
  floor.rotation.x = Math.PI / 2; // shape is in x/y, lay it flat: shape y -> three z (= game y)
  scene.add(floor);
  // field lines
  const lineMat = new THREE.LineBasicMaterial({ color: 0x3d4a40 });
  const mid = new THREE.BufferGeometry().setFromPoints([G(-4096, 0, 2), G(4096, 0, 2)]);
  scene.add(new THREE.Line(mid, lineMat));
  const circle = new THREE.BufferGeometry().setFromPoints(
    Array.from({ length: 65 }, (_, i) => G(Math.cos(i / 64 * Math.PI * 2) * 1000, Math.sin(i / 64 * Math.PI * 2) * 1000, 2)));
  scene.add(new THREE.Line(circle, lineMat));
  // walls: translucent panels + edge lines at floor and ceiling
  const outline = arenaOutline();
  const wallMat = new THREE.MeshBasicMaterial({ color: 0x9fb4ff, transparent: true, opacity: 0.04, side: THREE.DoubleSide, depthWrite: false });
  const edgeMat = new THREE.LineBasicMaterial({ color: 0x4a4f5a });
  for (const h of [0, CEILING]) {
    scene.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(outline.map(([x, y]) => G(x, y, h))), edgeMat));
  }
  outline.forEach(([x0, y0], i) => {
    const [x1, y1] = outline[(i + 1) % outline.length];
    const len = Math.hypot(x1 - x0, y1 - y0);
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(len, CEILING), wallMat);
    wall.position.copy(G((x0 + x1) / 2, (y0 + y1) / 2, CEILING / 2));
    wall.rotation.y = -Math.atan2(y1 - y0, x1 - x0);
    scene.add(wall);
    scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([G(x0, y0, 0), G(x0, y0, CEILING)]), edgeMat));
  });
  // goals
  [[-1, 0], [1, 1]].forEach(([side, team]) => {
    const goal = new THREE.Mesh(new THREE.BoxGeometry(1786, 643, 880),
      new THREE.MeshBasicMaterial({ color: TEAM[team], transparent: true, opacity: 0.25, depthWrite: false }));
    goal.position.copy(G(0, side * (5120 + 440), 321));
    scene.add(goal);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(goal.geometry), new THREE.LineBasicMaterial({ color: TEAM[team] }));
    edges.position.copy(goal.position);
    scene.add(edges);
  });

  // dynamic objects
  const ball = new THREE.Mesh(new THREE.SphereGeometry(BALL_R, 24, 16), new THREE.MeshStandardMaterial({ color: 0xf2f2f2, roughness: 0.4 }));
  scene.add(ball);
  const shadowMat = new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.45, depthWrite: false });
  const ballShadow = new THREE.Mesh(new THREE.CircleGeometry(BALL_R, 24), shadowMat);
  ballShadow.rotation.x = -Math.PI / 2;
  scene.add(ballShadow);
  const trailGeo = new THREE.BufferGeometry();
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }));
  scene.add(trail);

  let pads = [], cars = [], padsKey = "", carsKey = "";
  const padOn = new THREE.MeshBasicMaterial({ color: 0xf2a600 });
  const padOff = new THREE.MeshBasicMaterial({ color: 0x3a3a3a });

  function ensureObjects(ep) {
    const pk = JSON.stringify(ep.pads);
    if (pk !== padsKey) {
      pads.forEach((p) => scene.remove(p));
      pads = ep.pads.map(([x, y, big]) => {
        const m = new THREE.Mesh(new THREE.CylinderGeometry(big ? 110 : 60, big ? 110 : 60, 6, 20), padOn);
        m.position.copy(G(x, y, 4));
        scene.add(m);
        return m;
      });
      padsKey = pk;
    }
    const ck = JSON.stringify(ep.cars);
    if (ck !== carsKey) {
      cars.forEach((c) => scene.remove(c.group));
      cars = ep.cars.map((car) => {
        const group = makeCar(car.team);
        if (car.watched) {
          const ring = new THREE.Mesh(new THREE.TorusGeometry(110, 6, 8, 32), new THREE.MeshBasicMaterial({ color: 0xffffff }));
          ring.rotation.x = Math.PI / 2; ring.position.y = 2;
          group.add(ring);
        }
        const touch = new THREE.Mesh(new THREE.SphereGeometry(160, 16, 12),
          new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.25, depthWrite: false }));
        touch.visible = false; group.add(touch);
        const shadow = new THREE.Mesh(new THREE.PlaneGeometry(118, 84), shadowMat);
        shadow.rotation.x = -Math.PI / 2;
        scene.add(group); scene.add(shadow);
        return { group, touch, shadow, watched: car.watched };
      });
      carsKey = ck;
    }
  }

  const m4 = new THREE.Matrix4(), fwd = new THREE.Vector3(), up = new THREE.Vector3(), side = new THREE.Vector3();
  const camGoal = new THREE.Vector3(), lookGoal = new THREE.Vector3();
  let mode = "overview";

  function update(ep, fr, camMode) {
    ensureObjects(ep);
    const n = ep.frames.length;
    const i0 = Math.min(Math.floor(fr), n - 1), i1 = Math.min(i0 + 1, n - 1), t = Math.min(1, fr - i0);
    const A = ep.frames[i0], B = ep.frames[i1];
    const L = (k) => A[k] + (B[k] - A[k]) * t;
    const stride = ep.car_stride || 6;

    ball.position.copy(G(L(0), L(1), L(2)));
    ballShadow.position.set(ball.position.x, 3, ball.position.z);
    ballShadow.scale.setScalar(Math.max(0.4, 1 - L(2) / 3000));
    const pts = [];
    for (let k = Math.max(0, i0 - 20); k <= i0; k++) pts.push(G(ep.frames[k][0], ep.frames[k][1], ep.frames[k][2]));
    pts.push(ball.position.clone());
    trailGeo.setFromPoints(pts);

    const mask = A[3];
    pads.forEach((p, k) => { p.material = Math.floor(mask / 2 ** k) % 2 ? padOn : padOff; });

    let watched = null;
    cars.forEach((c, ci) => {
      const o = 5 + ci * stride;
      const flags = A[o + 5];
      c.group.visible = !(flags & 1);
      c.shadow.visible = c.group.visible;
      c.group.position.copy(G(L(o), L(o + 1), L(o + 2) - 17));
      if (stride >= 12) {
        fwd.copy(G(L(o + 6), L(o + 7), L(o + 8))).normalize();
        up.copy(G(L(o + 9), L(o + 10), L(o + 11))).normalize();
      } else { // old episodes: yaw only
        const yaw = A[o + 3];
        fwd.copy(G(Math.cos(yaw), Math.sin(yaw), 0)); up.set(0, 1, 0);
      }
      side.crossVectors(fwd, up).normalize();
      up.crossVectors(side, fwd).normalize();
      m4.makeBasis(fwd, up, side);
      c.group.quaternion.setFromRotationMatrix(m4);
      c.touch.visible = !!(flags & 4);
      c.shadow.position.set(c.group.position.x, 2, c.group.position.z);
      c.shadow.rotation.z = Math.atan2(fwd.z, fwd.x) * -1;
      if (c.watched) watched = { pos: c.group.position, fwd: fwd.clone() };
    });

    if (camMode !== mode) {
      mode = camMode;
      controls.enabled = mode === "overview";
      if (mode === "overview") { camera.position.set(-6800, 4800, 0); controls.target.set(0, 0, 0); }
    }
    if (mode === "ballcam" && watched) {
      // behind the watched car, looking at the ball (like ball cam in the game)
      const dir = new THREE.Vector3().subVectors(watched.pos, ball.position).setY(0);
      if (dir.lengthSq() < 1) dir.copy(watched.fwd).multiplyScalar(-1);
      dir.normalize();
      camGoal.copy(watched.pos).addScaledVector(dir, 650).add(new THREE.Vector3(0, 260, 0));
      lookGoal.copy(ball.position).lerp(watched.pos, 0.35);
      camera.position.lerp(camGoal, 0.15);
      controls.target.lerp(lookGoal, 0.2);
      camera.lookAt(controls.target);
    } else {
      controls.update();
    }
    renderer.render(scene, camera);
  }

  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    const size = renderer.getSize(new THREE.Vector2());
    if (size.x !== w || size.y !== h) {
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
  }

  return { update, resize, canvas: renderer.domElement };
}
