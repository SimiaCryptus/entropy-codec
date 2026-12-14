/**
 * 3D Workbench Model — Entropy Codec
 * A precision brass-and-slate Huffman compression press & codebook cylinder:
 * machined base with surprisal heatmap strip, a branching binary prefix tree,
 * and a rotating compression drum that compacts tall symbols into bit-packets.
 */
export default function createModel(THREE, opts = {}) {
  const accent = opts.accent ?? 0x34d399;
  const group = new THREE.Group();
  group.name = 'EntropyCodecModel';

  const steelMat = new THREE.MeshStandardMaterial({
    color: 0x222c3c,
    metalness: 0.72,
    roughness: 0.32,
  });
  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd6a54a,
    metalness: 0.85,
    roughness: 0.22,
  });
  const glowMat = new THREE.MeshStandardMaterial({
    color: accent,
    emissive: accent,
    emissiveIntensity: 0.65,
    metalness: 0.25,
    roughness: 0.22,
  });
  const warmGlowMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    emissive: 0xf59e0b,
    emissiveIntensity: 0.55,
    metalness: 0.25,
    roughness: 0.25,
  });

  // Heavy machined base plate
  const base = new THREE.Mesh(new THREE.BoxGeometry(1.12, 0.12, 0.82), steelMat);
  base.position.set(0, 0.06, 0);
  group.add(base);

  // Surprisal heatmap bar strip along front edge
  const heatColors = [0x38bdf8, 0x34d399, 0xa3e635, 0xfacc15, 0xf97316, 0xef4444];
  const heatBlocks = [];
  for (let i = 0; i < 6; i++) {
    const hMat = new THREE.MeshStandardMaterial({
      color: heatColors[i],
      emissive: heatColors[i],
      emissiveIntensity: 0.5,
      roughness: 0.25,
    });
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.04, 0.08), hMat);
    bar.position.set(-0.375 + i * 0.15, 0.135, 0.32);
    group.add(bar);
    heatBlocks.push(bar);
  }

  // Twin brass A-frame stanchions holding the compression drum
  const pillarGeo = new THREE.BoxGeometry(0.08, 0.56, 0.16);
  const leftPillar = new THREE.Mesh(pillarGeo, steelMat);
  leftPillar.position.set(-0.36, 0.38, -0.05);
  group.add(leftPillar);

  const rightPillar = new THREE.Mesh(pillarGeo, steelMat);
  rightPillar.position.set(0.36, 0.38, -0.05);
  group.add(rightPillar);

  // Top crossbeam
  const crossbeam = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.07, 0.14), brassMat);
  crossbeam.position.set(0, 0.66, -0.05);
  group.add(crossbeam);

  // Rotating slotted compression drum
  const drumGroup = new THREE.Group();
  drumGroup.position.set(0, 0.38, -0.05);
  group.add(drumGroup);

  const drumCore = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 0.58, 24), brassMat);
  drumCore.rotation.z = Math.PI / 2;
  drumGroup.add(drumCore);

  // Raised bit-ribs on drum
  for (let i = 0; i < 8; i++) {
    const angle = (i / 8) * Math.PI * 2;
    const rib = new THREE.Mesh(
      new THREE.BoxGeometry(0.52, 0.032, 0.035),
      i % 2 === 0 ? steelMat : glowMat
    );
    rib.position.set(0, Math.cos(angle) * 0.19, Math.sin(angle) * 0.19);
    rib.rotation.x = -angle;
    drumGroup.add(rib);
  }

  // Vertical compression piston pressing onto the drum
  const pistonGroup = new THREE.Group();
  pistonGroup.position.set(0, 0.72, -0.05);
  group.add(pistonGroup);

  const pistonRod = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.24, 16), steelMat);
  pistonGroup.add(pistonRod);
  const pistonCap = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.06, 20), brassMat);
  pistonCap.position.y = 0.12;
  pistonGroup.add(pistonCap);

  // Branching binary Huffman tree crest rising above the crossbeam
  const treeGroup = new THREE.Group();
  treeGroup.position.set(0, 0.74, -0.05);
  group.add(treeGroup);

  const addBranch = (p1, p2) => {
    const dir = new THREE.Vector3().subVectors(p2, p1);
    const len = dir.length();
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, len, 8), brassMat);
    rod.position.copy(p1).addScaledVector(dir, 0.5);
    rod.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    treeGroup.add(rod);
  };

  const rootPt = new THREE.Vector3(0, 0.34, 0);
  const midL = new THREE.Vector3(-0.2, 0.18, 0);
  const midR = new THREE.Vector3(0.2, 0.18, 0);
  const leaf1 = new THREE.Vector3(-0.33, 0.02, 0);
  const leaf2 = new THREE.Vector3(-0.08, 0.02, 0);
  const leaf3 = new THREE.Vector3(0.08, 0.02, 0);
  const leaf4 = new THREE.Vector3(0.33, 0.02, 0);

  addBranch(rootPt, midL);
  addBranch(rootPt, midR);
  addBranch(midL, leaf1);
  addBranch(midL, leaf2);
  addBranch(midR, leaf3);
  addBranch(midR, leaf4);

  const leafSpheres = [rootPt, midL, midR, leaf1, leaf2, leaf3, leaf4].map((pt, i) => {
    const s = new THREE.Mesh(
      new THREE.SphereGeometry(i === 0 ? 0.048 : 0.036, 14, 14),
      i % 2 === 0 ? glowMat : warmGlowMat
    );
    s.position.copy(pt);
    treeGroup.add(s);
    return s;
  });

  return {
    group,
    animate(t, _dt, state = {}) {
      const speed = state.hovered || state.selected ? 2.4 : 0.9;
      drumGroup.rotation.x = t * 1.15 * speed;
      pistonGroup.position.y = 0.72 + Math.sin(t * 2.2 * speed) * 0.045;
      treeGroup.rotation.y = Math.sin(t * 0.6) * 0.22;

      for (let i = 0; i < heatBlocks.length; i++) {
        const pulse = 0.65 + 0.55 * Math.abs(Math.sin(t * 1.8 + i * 0.55));
        heatBlocks[i].scale.y = pulse;
      }

      for (let i = 0; i < leafSpheres.length; i++) {
        const sc = 0.92 + 0.16 * Math.sin(t * 2.6 - i * 0.5);
        leafSpheres[i].scale.setScalar(sc);
      }
    },
  };
}
