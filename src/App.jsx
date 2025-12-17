import React, { useState, useRef, useEffect } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Text, Line } from "@react-three/drei";
import * as THREE from "three";
import "./App.css";

// SECTION 1: RRT* ALGORITHM LOGIC

function distSegmentToPoint(a, b, p) {
  const ab = new THREE.Vector3().subVectors(b, a);
  const ap = new THREE.Vector3().subVectors(p, a);
  if (ab.lengthSq() === 0) return ap.length();
  const t = Math.max(0, Math.min(1, ap.dot(ab) / ab.lengthSq()));
  const closest = new THREE.Vector3().copy(a).add(ab.multiplyScalar(t));
  return p.distanceTo(closest);
}

function checkCollision(p1, p2, obstacles) {
  for (let obs of obstacles) {
    const obsCenter = new THREE.Vector3(obs.x, obs.y, obs.z);
    const dist = distSegmentToPoint(p1, p2, obsCenter);
    if (dist <= obs.r + 0.2) return true;
  }
  return false;
}

class Node {
  constructor(pos) {
    this.pos = pos;
    this.parent = null;
    this.cost = 0;
  }
}

class RRTStarRunner {
  constructor(startPos, goalPos, obstacles, bounds) {
    this.start = new Node(new THREE.Vector3(...startPos));
    this.goal = new Node(new THREE.Vector3(...goalPos));
    this.obstacles = obstacles;
    this.bounds = bounds;
    this.stepSize = 2.0;
    this.searchRadius = 5.0;
    this.nodes = [this.start];
  }

  getRandomPos() {
    if (Math.random() > 0.9) return this.goal.pos.clone();
    return new THREE.Vector3(
      THREE.MathUtils.randFloat(this.bounds[0], this.bounds[1]),
      THREE.MathUtils.randFloat(this.bounds[0], this.bounds[1]),
      THREE.MathUtils.randFloat(this.bounds[0], this.bounds[1])
    );
  }

  getNearest(pos) {
    let nearestNode = null;
    let minDist = Infinity;
    for (let node of this.nodes) {
      const d = node.pos.distanceTo(pos);
      if (d < minDist) {
        minDist = d;
        nearestNode = node;
      }
    }
    return nearestNode;
  }

  step() {
    const rndPos = this.getRandomPos();
    const nearestNode = this.getNearest(rndPos);

    const direction = new THREE.Vector3().subVectors(rndPos, nearestNode.pos);
    const dist = direction.length();
    if (dist > this.stepSize) {
      direction.normalize().multiplyScalar(this.stepSize);
    }
    const newPos = new THREE.Vector3().copy(nearestNode.pos).add(direction);

    if (!checkCollision(nearestNode.pos, newPos, this.obstacles)) {
      const newNode = new Node(newPos);
      newNode.parent = nearestNode;
      newNode.cost = nearestNode.cost + nearestNode.pos.distanceTo(newPos);

      const neighbors = this.nodes.filter(
        (n) => n.pos.distanceTo(newPos) < this.searchRadius
      );
      for (let nearNode of neighbors) {
        const newCost = nearNode.cost + nearNode.pos.distanceTo(newPos);
        if (newCost < newNode.cost) {
          if (!checkCollision(nearNode.pos, newPos, this.obstacles)) {
            newNode.parent = nearNode;
            newNode.cost = newCost;
          }
        }
      }
      this.nodes.push(newNode);
      return { start: newNode.parent.pos, end: newNode.pos, success: true };
    }
    return { success: false };
  }

  getPath() {
    let bestNode = this.getNearest(this.goal.pos);
    const path = [];
    let curr = bestNode;
    while (curr) {
      path.push(curr.pos);
      curr = curr.parent;
    }
    if (path.length < 2) return null;
    const rawPath = path.reverse();
    const curve = new THREE.CatmullRomCurve3(rawPath);
    const smoothPath = curve.getPoints(60);
    return { raw: rawPath, smooth: smoothPath };
  }
}

// SECTION 2: 3D COMPONENTS

const Obstacle = ({ x, y, z, r }) => (
  <mesh position={[x, y, z]}>
    <sphereGeometry args={[r, 32, 32]} />
    <meshStandardMaterial
      color="#ff4444"
      transparent
      opacity={0.6}
      roughness={0.1}
    />
  </mesh>
);

const TreeVis = ({ edges }) => {
  const ref = useRef();
  useEffect(() => {
    if (!ref.current) return;
    const positions = new Float32Array(edges.length * 6);
    edges.forEach((edge, i) => {
      positions[i * 6] = edge.start.x;
      positions[i * 6 + 1] = edge.start.y;
      positions[i * 6 + 2] = edge.start.z;
      positions[i * 6 + 3] = edge.end.x;
      positions[i * 6 + 4] = edge.end.y;
      positions[i * 6 + 5] = edge.end.z;
    });
    ref.current.geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3)
    );
    ref.current.geometry.attributes.position.needsUpdate = true;
  }, [edges]);

  return (
    <lineSegments ref={ref}>
      <bufferGeometry />
      <lineBasicMaterial color="#666" opacity={0.3} transparent />
    </lineSegments>
  );
};

const Pipe = ({ path }) => {
  if (!path || path.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(path);
  return (
    <mesh>
      <tubeGeometry args={[curve, 64, 0.4, 8, false]} />
      <meshPhysicalMaterial
        color="#00d2ff"
        metalness={0.8}
        roughness={0.2}
        clearcoat={1}
      />
    </mesh>
  );
};

// SECTION 3: MAIN APP

export default function App() {
  const [startPos, setStartPos] = useState([-8, -8, -8]);
  const [goalPos, setGoalPos] = useState([8, 8, 8]);
  const [obstacles, setObstacles] = useState([
    { x: 0, y: 0, z: 0, r: 3 },
    { x: 5, y: 5, z: 5, r: 2 },
    { x: -4, y: 2, z: -2, r: 2.5 },
  ]);

  const [showTree, setShowTree] = useState(true);
  const [pathMode, setPathMode] = useState("smooth");

  const [edges, setEdges] = useState([]);
  const [solution, setSolution] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState(0);

  const runnerRef = useRef(null);
  const MAX_ITER = 2000;

  const startRRT = () => {
    setEdges([]);
    setSolution(null);
    setIsRunning(true);
    setProgress(0);
    runnerRef.current = new RRTStarRunner(
      startPos,
      goalPos,
      obstacles,
      [-10, 10]
    );
  };

  const addRandomObstacle = () => {
    const rand = (min, max) =>
      parseFloat((Math.random() * (max - min) + min).toFixed(1));
    setObstacles([
      ...obstacles,
      { x: rand(-8, 8), y: rand(-8, 8), z: rand(-8, 8), r: rand(1.5, 3.5) },
    ]);
  };

  const deleteObstacle = (index) => {
    setObstacles((prev) => prev.filter((_, i) => i !== index));
  };

  useEffect(() => {
    if (!isRunning) return;
    let iter = 0;
    const interval = setInterval(() => {
      if (!runnerRef.current) return;
      const newEdges = [];
      for (let i = 0; i < 30; i++) {
        const res = runnerRef.current.step();
        if (res.success) newEdges.push(res);
        iter++;
      }
      setEdges((prev) => [...prev, ...newEdges]);
      setProgress(Math.floor((iter / MAX_ITER) * 100));
      if (iter >= MAX_ITER) {
        setIsRunning(false);
        setSolution(runnerRef.current.getPath());
        clearInterval(interval);
      }
    }, 16);
    return () => clearInterval(interval);
  }, [isRunning]);

  return (
    <div className="app-container">
      <div className="controls-card">
        <h2>Generative Pipe Routing</h2>

        <div className="toggle-row">
          <span className="toggle-label">Show RRT Search Tree</span>
          <label className="switch">
            <input
              type="checkbox"
              checked={showTree}
              onChange={(e) => setShowTree(e.target.checked)}
            />
            <span className="slider"></span>
          </label>
        </div>

        <div className="mode-toggle-group">
          <button
            className={`mode-btn raw ${pathMode === "raw" ? "active" : ""}`}
            onClick={() => setPathMode("raw")}
          >
            Raw Path
          </button>
          <button
            className={`mode-btn smooth ${
              pathMode === "smooth" ? "active" : ""
            }`}
            onClick={() => setPathMode("smooth")}
          >
            Smooth Pipe
          </button>
        </div>

        <div className="input-group">
          <label className="label-text">Source (x,y,z)</label>
          <div className="coord-row">
            {startPos.map((v, i) => (
              <input
                key={i}
                type="number"
                className="coord-input"
                value={v}
                onChange={(e) => {
                  const n = [...startPos];
                  n[i] = parseFloat(e.target.value);
                  setStartPos(n);
                }}
              />
            ))}
          </div>
        </div>

        <div className="input-group">
          <label className="label-text">Sink (x,y,z)</label>
          <div className="coord-row">
            {goalPos.map((v, i) => (
              <input
                key={i}
                type="number"
                className="coord-input"
                value={v}
                onChange={(e) => {
                  const n = [...goalPos];
                  n[i] = parseFloat(e.target.value);
                  setGoalPos(n);
                }}
              />
            ))}
          </div>
        </div>

        <div className="input-group">
          <label className="label-text">Obstacles (x,y,z, r)</label>
          <div className="obstacle-list">
            {obstacles.map((obs, idx) => (
              <div key={idx} className="obstacle-row">
                <input
                  type="number"
                  value={obs.x}
                  readOnly
                  className="obs-input"
                />
                <input
                  type="number"
                  value={obs.y}
                  readOnly
                  className="obs-input"
                />
                <input
                  type="number"
                  value={obs.z}
                  readOnly
                  className="obs-input"
                />
                <input
                  type="number"
                  value={obs.r}
                  readOnly
                  className="obs-input"
                />
                <button
                  onClick={() => deleteObstacle(idx)}
                  className="btn-delete"
                >
                  ×
                </button>
              </div>
            ))}
          </div>
          <button onClick={addRandomObstacle} className="btn-add">
            + Random Obstacle
          </button>
        </div>

        <button
          onClick={startRRT}
          disabled={isRunning}
          className="btn-generate"
        >
          {isRunning ? `Optimizing... ${progress}%` : "Generate Pipe"}
        </button>
      </div>

      <Canvas camera={{ position: [20, 20, 20], fov: 45 }}>
        <OrbitControls makeDefault />
        <ambientLight intensity={0.5} />
        <pointLight position={[10, 10, 10]} intensity={1} />
        <pointLight position={[-10, -10, -10]} intensity={0.5} />
        <gridHelper args={[20, 20, 0x444444, 0x222222]} />
        <axesHelper args={[2]} />

        <mesh position={startPos}>
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial color="#00ff00" />
        </mesh>
        <Text
          position={[startPos[0], startPos[1] + 1, startPos[2]]}
          fontSize={1}
          color="white"
        >
          Start
        </Text>

        <mesh position={goalPos}>
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial color="#0000ff" />
        </mesh>
        <Text
          position={[goalPos[0], goalPos[1] + 1, goalPos[2]]}
          fontSize={1}
          color="white"
        >
          Goal
        </Text>

        {obstacles.map((obs, i) => (
          <Obstacle key={i} {...obs} />
        ))}

        {showTree && <TreeVis edges={edges} />}

        {solution && pathMode === "raw" && (
          <Line points={solution.raw} color="#eebb00" lineWidth={4} />
        )}

        {solution && pathMode === "smooth" && <Pipe path={solution.smooth} />}
      </Canvas>
    </div>
  );
}
