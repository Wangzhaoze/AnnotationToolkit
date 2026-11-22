import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import type { Box, Vec3 } from "../lib/types";

export type ViewMode = "persp" | "top" | "chase";
export type BoxStyle = {
  color: string; width: number; dashed?: boolean; opacity?: number; label?: string | null; labelClass?: string; pickable?: boolean;
  /** Buttons shown next to the label (✓ / ✗ on the open object). */
  actions?: BoxAction[];
};
export type BoxAction = { text: string; kind: "confirm" | "revert"; title: string; disabled?: boolean; run: () => void };
export type SceneCallbacks = {
  onPick?: (id: string | null, kind: "box" | "proposal" | "candidate" | null) => void;
  onHover?: (id: string | null) => void;
  onTransformStart?: () => void;
  onTransform?: (patch: Partial<Box>) => void;
  onTransformEnd?: () => void;
};

const POINT_VERTEX = /* glsl */ `
  attribute float intensity;
  uniform float uSize; uniform float uPersp; uniform int uMode; uniform float uPixelRatio;
  uniform mat4 uBoxInv; uniform vec3 uBoxHalf; uniform float uHasBox;
  varying vec3 vColor; varying float vAlpha;
  vec3 turbo(float x) {
    x = clamp(x, 0.0, 1.0);
    vec4 kr = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    vec4 kg = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    vec4 kb = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    vec2 kr2 = vec2(-152.94239396, 59.28637943); vec2 kg2 = vec2(4.27729857, 2.82956604); vec2 kb2 = vec2(-89.90310912, 27.34824973);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x); vec2 v2 = v4.zw * v4.z;
    return vec3(dot(v4, kr) + dot(v2, kr2), dot(v4, kg) + dot(v2, kg2), dot(v4, kb) + dot(v2, kb2));
  }
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float s = uSize * uPixelRatio;
    if (uPersp > 0.5) s *= clamp(22.0 / max(-mv.z, 0.1), 0.55, 2.6);
    float t;
    if (uMode == 0) t = (position.z + 2.6) / 5.5;
    else if (uMode == 1) t = sqrt(clamp(intensity, 0.0, 1.0)) * 1.4;
    else t = length(position.xy) / 70.0;
    vColor = turbo(0.08 + 0.84 * clamp(t, 0.0, 1.0)) * 0.92;
    vAlpha = 1.0;
    if (uHasBox > 0.5) {
      vec3 l = (uBoxInv * vec4(position, 1.0)).xyz;
      if (all(lessThanEqual(abs(l), uBoxHalf + vec3(0.04)))) { vColor = vec3(1.0, 0.86, 0.25); s *= 1.5; }
      else vColor *= 0.72;
    }
    gl_PointSize = s;
  }`;
const POINT_FRAGMENT = /* glsl */ `
  varying vec3 vColor; varying float vAlpha;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    if (dot(c, c) > 0.25) discard;
    gl_FragColor = vec4(vColor, vAlpha);
  }`;

const UNIT_EDGES = (() => {
  const s = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]].map((v) => v.map((x) => x / 2));
  const e = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7], [1, 6], [2, 5]];
  return e.flatMap(([a, b]) => [...s[a], ...s[b]]);
})();

export class LidarScene {
  renderer: THREE.WebGLRenderer;
  labels: CSS2DRenderer;
  scene = new THREE.Scene();
  persp: THREE.PerspectiveCamera;
  ortho: THREE.OrthographicCamera;
  camera: THREE.Camera;
  controls!: OrbitControls;
  transform!: TransformControls;
  mode: ViewMode = "persp";
  private container: HTMLElement;
  private callbacks: SceneCallbacks;
  private points: THREE.Points;
  private pointMaterial: THREE.ShaderMaterial;
  private boxGroup = new THREE.Group();
  private extraGroup = new THREE.Group();
  private trajectoryGroup = new THREE.Group();
  private fovGroup = new THREE.Group();
  private proxy = new THREE.Object3D();
  private materials = new Map<string, LineMaterial>();
  private pickables: THREE.Object3D[] = [];
  private unitBox = new THREE.BoxGeometry(1, 1, 1);
  private dirty = true;
  private frame = 0;
  private resizeObserver: ResizeObserver;
  private pointerDown: { x: number; y: number } | null = null;
  private dragging = false;
  private attachedId: string | null = null;
  private raycaster = new THREE.Raycaster();

  constructor(container: HTMLElement, callbacks: SceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(new THREE.Color("#070a0f"));
    container.appendChild(this.renderer.domElement);
    this.labels = new CSS2DRenderer();
    Object.assign(this.labels.domElement.style, { position: "absolute", inset: "0", pointerEvents: "none" });
    container.appendChild(this.labels.domElement);

    THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
    this.persp = new THREE.PerspectiveCamera(55, 1, 0.1, 2000);
    this.persp.up.set(0, 0, 1);
    this.ortho = new THREE.OrthographicCamera(-30, 30, 30, -30, -500, 1000);
    this.ortho.up.set(0, 0, 1);
    this.camera = this.persp;

    this.pointMaterial = new THREE.ShaderMaterial({
      vertexShader: POINT_VERTEX,
      fragmentShader: POINT_FRAGMENT,
      uniforms: {
        uSize: { value: 2.2 }, uPersp: { value: 1 }, uMode: { value: 0 }, uPixelRatio: { value: this.renderer.getPixelRatio() },
        uBoxInv: { value: new THREE.Matrix4() }, uBoxHalf: { value: new THREE.Vector3() }, uHasBox: { value: 0 },
      },
    });
    this.points = new THREE.Points(new THREE.BufferGeometry(), this.pointMaterial);
    this.points.frustumCulled = false;
    this.scene.add(this.points, this.boxGroup, this.extraGroup, this.trajectoryGroup, this.fovGroup, this.proxy);
    this.addGround();
    this.setupControls();

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
    this.setView("persp");
    const el = this.renderer.domElement;
    el.addEventListener("pointerdown", this.onPointerDown);
    el.addEventListener("pointerup", this.onPointerUp);
    el.addEventListener("pointermove", this.onPointerMove);
    el.addEventListener("dblclick", this.onDoubleClick);
    this.loop();
  }

  // ----------------------------------------------------------- setup
  private addGround() {
    const ring = new THREE.LineBasicMaterial({ color: 0x1f2a3a, transparent: true, opacity: 0.9 });
    for (let r = 10; r <= 80; r += 10) {
      const pts: THREE.Vector3[] = [];
      for (let a = 0; a <= 128; a++) pts.push(new THREE.Vector3(r * Math.cos((a / 128) * Math.PI * 2), r * Math.sin((a / 128) * Math.PI * 2), -1.9));
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ring);
      this.scene.add(line);
    }
    const axes = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-80, 0, -1.9), new THREE.Vector3(80, 0, -1.9), new THREE.Vector3(0, -80, -1.9), new THREE.Vector3(0, 80, -1.9)]),
      new THREE.LineBasicMaterial({ color: 0x1a2332 }),
    );
    this.scene.add(axes);
    const ego = new THREE.Mesh(
      new THREE.ShapeGeometry(new THREE.Shape([new THREE.Vector2(1.2, 0), new THREE.Vector2(-1.4, 0.9), new THREE.Vector2(-0.8, 0), new THREE.Vector2(-1.4, -0.9)])),
      new THREE.MeshBasicMaterial({ color: 0x5b8cff, transparent: true, opacity: 0.85, side: THREE.DoubleSide }),
    );
    ego.position.z = -1.85;
    this.scene.add(ego);
  }

  private setupControls() {
    this.controls?.dispose();
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.14;
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    this.controls.addEventListener("change", () => (this.dirty = true));
    if (this.transform) {
      this.transform.camera = this.camera;
      return;
    }
    this.transform = new TransformControls(this.camera, this.renderer.domElement);
    this.transform.setSize(0.8);
    this.transform.setSpace("local");
    this.scene.add(this.transform.getHelper());
    this.transform.addEventListener("dragging-changed", (e) => {
      const active = Boolean((e as unknown as { value: boolean }).value);
      this.controls.enabled = !active;
      this.dragging = active;
      if (active) this.callbacks.onTransformStart?.();
      else this.callbacks.onTransformEnd?.();
    });
    this.transform.addEventListener("objectChange", () => {
      const e = new THREE.Euler().setFromQuaternion(this.proxy.quaternion, "ZYX");
      this.callbacks.onTransform?.({
        center: { x: this.proxy.position.x, y: this.proxy.position.y, z: this.proxy.position.z },
        roll: e.x, pitch: e.y, yaw: e.z,
      });
    });
    this.transform.addEventListener("change", () => (this.dirty = true));
  }

  private resize() {
    const w = Math.max(1, this.container.clientWidth), h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    this.persp.aspect = w / h;
    this.persp.updateProjectionMatrix();
    const half = (this.ortho.top - this.ortho.bottom) / 2;
    this.ortho.left = (-half * w) / h;
    this.ortho.right = (half * w) / h;
    this.ortho.updateProjectionMatrix();
    for (const m of this.materials.values()) m.resolution.set(w, h);
    this.dirty = true;
  }

  private loop = () => {
    this.frame = requestAnimationFrame(this.loop);
    const moved = this.controls.update();
    if (moved || this.dirty) {
      this.dirty = false;
      this.renderer.render(this.scene, this.camera);
      this.labels.render(this.scene, this.camera);
    }
  };

  dispose() {
    cancelAnimationFrame(this.frame);
    this.resizeObserver.disconnect();
    this.transform.detach();
    this.transform.dispose();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.labels.domElement.remove();
  }

  // ----------------------------------------------------------- picking
  private ndc(e: PointerEvent | MouseEvent) {
    const r = this.renderer.domElement.getBoundingClientRect();
    return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  }

  private pick(e: PointerEvent | MouseEvent): THREE.Object3D | null {
    this.raycaster.setFromCamera(this.ndc(e), this.camera);
    const hits = this.raycaster.intersectObjects(this.pickables, false);
    if (!hits.length) return null;
    // Prefer the smallest box under the cursor (pedestrians inside bus boxes etc.).
    hits.sort((a, b) => (a.object.userData.volume ?? 0) - (b.object.userData.volume ?? 0));
    return hits[0].object;
  }

  private onPointerDown = (e: PointerEvent) => {
    this.pointerDown = { x: e.clientX, y: e.clientY };
  };

  private onPointerUp = (e: PointerEvent) => {
    const start = this.pointerDown;
    this.pointerDown = null;
    if (!start || this.dragging || e.button !== 0) return;
    if (Math.hypot(e.clientX - start.x, e.clientY - start.y) > 4) return;
    const hit = this.pick(e);
    this.callbacks.onPick?.(hit ? hit.userData.id : null, hit ? hit.userData.kind : null);
  };

  private hoverId: string | null = null;
  private onPointerMove = (e: PointerEvent) => {
    if (this.pointerDown || this.dragging) return;
    const hit = this.pick(e);
    const id = hit?.userData.kind === "box" ? hit.userData.id : null;
    if (id !== this.hoverId) {
      this.hoverId = id;
      this.renderer.domElement.style.cursor = hit ? "pointer" : "";
      this.callbacks.onHover?.(id);
    }
  };

  private onDoubleClick = (e: MouseEvent) => {
    const hit = this.pick(e);
    if (hit) this.focusOn(hit.userData.center as Vec3, hit.userData.extent as number);
  };

  // ----------------------------------------------------------- content
  setPoints(points: Float32Array | null) {
    const geometry = new THREE.BufferGeometry();
    if (points && points.length >= 4) {
      const buffer = new THREE.InterleavedBuffer(points, 4);
      geometry.setAttribute("position", new THREE.InterleavedBufferAttribute(buffer, 3, 0));
      geometry.setAttribute("intensity", new THREE.InterleavedBufferAttribute(buffer, 1, 3));
    }
    this.points.geometry.dispose();
    this.points.geometry = geometry;
    this.dirty = true;
  }

  setPointStyle(mode: "height" | "intensity" | "distance", size: number) {
    this.pointMaterial.uniforms.uMode.value = mode === "height" ? 0 : mode === "intensity" ? 1 : 2;
    this.pointMaterial.uniforms.uSize.value = size;
    this.dirty = true;
  }

  /** Highlight returns inside the given box in the point shader. */
  setHighlightBox(box: Box | null) {
    const u = this.pointMaterial.uniforms;
    if (!box) {
      u.uHasBox.value = 0;
    } else {
      const m = new THREE.Matrix4().compose(
        new THREE.Vector3(box.center.x, box.center.y, box.center.z),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(box.roll || 0, box.pitch || 0, box.yaw || 0, "ZYX")),
        new THREE.Vector3(1, 1, 1),
      );
      u.uBoxInv.value.copy(m).invert();
      u.uBoxHalf.value.set(box.size.x / 2, box.size.y / 2, box.size.z / 2);
      u.uHasBox.value = 1;
    }
    this.dirty = true;
  }

  private material(color: string, width: number, dashed = false, opacity = 1) {
    const key = `${color}|${width}|${dashed}|${opacity}`;
    let m = this.materials.get(key);
    if (!m) {
      m = new LineMaterial({ color: new THREE.Color(color).getHex(), linewidth: width, dashed, dashSize: 0.35, gapSize: 0.22, transparent: opacity < 1, opacity, worldUnits: false });
      m.resolution.set(this.container.clientWidth, this.container.clientHeight);
      this.materials.set(key, m);
    }
    return m;
  }

  private makeBox(box: Box, style: BoxStyle, kind: "box" | "proposal" | "candidate" | "preview") {
    const group = new THREE.Group();
    group.position.set(box.center.x, box.center.y, box.center.z);
    group.rotation.set(box.roll || 0, box.pitch || 0, box.yaw || 0, "ZYX");
    const geometry = new LineSegmentsGeometry().setPositions(UNIT_EDGES);
    const lines = new LineSegments2(geometry, this.material(style.color, style.width, style.dashed, style.opacity ?? 1));
    if (style.dashed) lines.computeLineDistances();
    lines.scale.set(box.size.x, box.size.y, box.size.z);
    group.add(lines);
    const fill = new THREE.Mesh(this.unitBox, new THREE.MeshBasicMaterial({ color: style.color, transparent: true, opacity: kind === "box" ? (style.width > 2 ? 0.16 : 0.05) : 0.06, depthWrite: false }));
    fill.scale.copy(lines.scale);
    fill.userData = { id: box.id, kind, center: box.center, extent: Math.max(box.size.x, box.size.y, 3), volume: box.size.x * box.size.y * box.size.z };
    group.add(fill);
    if (style.pickable !== false) this.pickables.push(fill);
    if (style.label || style.actions?.length) {
      const div = document.createElement("div");
      div.className = `box-label ${style.labelClass ?? ""} ${style.actions?.length ? "with-actions" : ""}`;
      const text = document.createElement("span");
      text.className = "box-label-text";
      text.style.background = style.color;
      text.innerHTML = style.label ?? "";
      div.appendChild(text);
      for (const action of style.actions ?? []) {
        const button = document.createElement("button");
        button.className = `box-act ${action.kind}`;
        button.textContent = action.text;
        button.title = action.title;
        button.disabled = !!action.disabled;
        button.addEventListener("pointerdown", (e) => e.stopPropagation());
        button.addEventListener("pointerup", (e) => e.stopPropagation());
        button.addEventListener("click", (e) => {
          e.stopPropagation();
          action.run();
        });
        div.appendChild(button);
      }
      const label = new CSS2DObject(div);
      label.position.set(0, 0, box.size.z / 2 + 0.2);
      group.add(label);
    }
    return group;
  }

  private clearGroup(group: THREE.Group) {
    for (const child of [...group.children]) {
      child.traverse((o) => {
        if (o instanceof CSS2DObject) o.element.remove();
        if (o instanceof LineSegments2) o.geometry.dispose();
        if (o instanceof THREE.Mesh && o.material instanceof THREE.Material) o.material.dispose();
      });
      group.remove(child);
    }
  }

  setBoxes(boxes: { box: Box; style: BoxStyle }[], extras: { box: Box; style: BoxStyle; kind: "proposal" | "candidate" | "preview" }[]) {
    this.pickables = [];
    this.clearGroup(this.boxGroup);
    this.clearGroup(this.extraGroup);
    for (const { box, style } of boxes) this.boxGroup.add(this.makeBox(box, style, "box"));
    for (const { box, style, kind } of extras) this.extraGroup.add(this.makeBox(box, { ...style, pickable: kind !== "preview" }, kind));
    this.dirty = true;
  }

  /** Attach the gizmo to a box; null detaches. */
  attach(box: Box | null, mode: "translate" | "rotate" | null) {
    if (!box || !mode) {
      this.transform.detach();
      this.attachedId = null;
      this.dirty = true;
      return;
    }
    if (!this.dragging) {
      this.proxy.position.set(box.center.x, box.center.y, box.center.z);
      this.proxy.rotation.set(box.roll || 0, box.pitch || 0, box.yaw || 0, "ZYX");
    }
    if (this.attachedId !== box.id || this.transform.mode !== mode || !this.transform.object) {
      this.transform.attach(this.proxy);
      this.transform.setMode(mode);
      this.transform.showX = mode === "translate";
      this.transform.showY = mode === "translate";
      this.transform.showZ = true;
      this.attachedId = box.id;
    }
    this.dirty = true;
  }

  setTrajectory(points: Vec3[], current: number, color: string) {
    this.clearGroup(this.trajectoryGroup);
    if (points.length < 2) {
      this.dirty = true;
      return;
    }
    const positions: number[] = [];
    for (let i = 1; i < points.length; i++) positions.push(points[i - 1].x, points[i - 1].y, points[i - 1].z, points[i].x, points[i].y, points[i].z);
    const line = new LineSegments2(new LineSegmentsGeometry().setPositions(positions), this.material(color, 2, false, 0.75));
    this.trajectoryGroup.add(line);
    const dots = new THREE.Points(
      new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(p.x, p.y, p.z))),
      new THREE.PointsMaterial({ color, size: 4, sizeAttenuation: false }),
    );
    this.trajectoryGroup.add(dots);
    if (current >= 0 && points[current]) {
      const marker = new THREE.Mesh(new THREE.SphereGeometry(0.18, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffffff }));
      marker.position.set(points[current].x, points[current].y, points[current].z);
      this.trajectoryGroup.add(marker);
    }
    this.dirty = true;
  }

  /** Camera field-of-view wedge on the ground, from the LiDAR->camera matrix and intrinsics. */
  setCameraFov(T: number[][] | null, K: number[][] | null, width: number, height: number) {
    this.clearGroup(this.fovGroup);
    if (!T || !K) return;
    const R = [[T[0][0], T[0][1], T[0][2]], [T[1][0], T[1][1], T[1][2]], [T[2][0], T[2][1], T[2][2]]];
    const t = [T[0][3], T[1][3], T[2][3]];
    const origin = [0, 1, 2].map((j) => -(R[0][j] * t[0] + R[1][j] * t[1] + R[2][j] * t[2]));
    const ray = (u: number, v: number) => {
      const d = [(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1];
      const w = [0, 1, 2].map((j) => R[0][j] * d[0] + R[1][j] * d[1] + R[2][j] * d[2]);
      const n = Math.hypot(w[0], w[1]);
      return [w[0] / n, w[1] / n];
    };
    const z = -1.88;
    const positions: number[] = [];
    for (const u of [0, width]) {
      const [dx, dy] = ray(u, height / 2);
      positions.push(origin[0], origin[1], z, origin[0] + dx * 60, origin[1] + dy * 60, z);
    }
    const line = new LineSegments2(new LineSegmentsGeometry().setPositions(positions), this.material("#5b8cff", 1.2, true, 0.5));
    line.computeLineDistances();
    this.fovGroup.add(line);
    this.dirty = true;
  }

  // ----------------------------------------------------------- view
  setView(mode: ViewMode) {
    this.mode = mode;
    const target = this.controls?.target.clone() ?? new THREE.Vector3(15, 0, 0);
    if (mode === "top") {
      this.camera = this.ortho;
      this.ortho.position.set(target.x - 0.01, target.y, 120);
      this.ortho.zoom = 1;
      this.ortho.updateProjectionMatrix();
    } else {
      this.camera = this.persp;
      if (mode === "chase") {
        target.set(18, 0, 0);
        this.persp.position.set(-14, 0, 9);
      } else {
        this.persp.position.set(target.x - 22, target.y - 18, 22);
      }
    }
    this.pointMaterial.uniforms.uPersp.value = mode === "top" ? 0 : 1;
    this.setupControls();
    this.controls.target.copy(target);
    this.controls.enableRotate = mode !== "top";
    this.controls.update();
    this.dirty = true;
  }

  focusOn(center: Vec3, extent = 6) {
    const target = new THREE.Vector3(center.x, center.y, center.z);
    const offset = this.camera.position.clone().sub(this.controls.target);
    this.controls.target.copy(target);
    if (this.mode === "top") {
      this.ortho.position.set(target.x - 0.01, target.y, 120);
      this.ortho.zoom = Math.max(0.6, Math.min(6, 18 / extent));
      this.ortho.updateProjectionMatrix();
    } else {
      const distance = Math.max(8, extent * 2.4);
      offset.setLength(distance);
      this.camera.position.copy(target).add(offset);
    }
    this.controls.update();
    this.dirty = true;
  }

  setTransformSnap(fine: boolean) {
    this.transform.setTranslationSnap(fine ? 0.02 : null);
    this.transform.setRotationSnap(fine ? THREE.MathUtils.degToRad(0.5) : null);
  }

  invalidate() {
    this.dirty = true;
  }
}
