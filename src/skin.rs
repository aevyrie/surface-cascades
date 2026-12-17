//! Skinned meshes (glTF skins), drawn by the raster pass: skinned in its vertex stage (raster.wgsl `vs_skin`,
//! linear-blend skinning by the joint matrices of Bevy's animation) into the G-buffer, where they are lit like any
//! surface. They are in no distance field and have no probes, so they cast no shadow and add no bounce
//! (docs/ALGORITHM.md, Skinned meshes).

use bevy::math::Vec3;

/// A skinned mesh in its bind pose (mesh space), joints indexed into the scene's joint list.
#[derive(Default)]
pub struct SkinMesh {
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    pub uv: Vec<[f32; 2]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub vmat: Vec<u32>,
    pub tris: Vec<[u32; 3]>,
}

/// Raster payload: 5 vec4 per vertex ((pos, u), (normal, v), joints, weights, (material, -, -, -)) and the
/// triangles' vertex indices.
#[derive(Clone, Default)]
pub struct SkinRaster {
    pub vtx: Vec<[f32; 4]>,
    pub idx: Vec<u32>,
    pub joints: usize,
}

impl SkinMesh {
    /// The raster payload; `joints`: the scene's joint count.
    pub fn raster(&self, joints: usize) -> SkinRaster {
        let mut vtx = Vec::with_capacity(self.pos.len() * 5);
        for i in 0..self.pos.len() {
            let (p, n, uv) = (self.pos[i], self.nrm[i], self.uv[i]);
            vtx.push([p.x, p.y, p.z, uv[0]]);
            vtx.push([n.x, n.y, n.z, uv[1]]);
            vtx.push(self.joints[i].map(|j| j as f32));
            vtx.push(self.weights[i]);
            vtx.push([self.vmat[i] as f32, 0.0, 0.0, 0.0]);
        }
        SkinRaster { vtx, idx: self.tris.iter().flatten().copied().collect(), joints }
    }
}
