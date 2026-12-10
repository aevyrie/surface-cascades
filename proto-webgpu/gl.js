// Small WebGL2 helpers shared by every module.

export const HEADER = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp sampler3D;
`;

export const VS_FULL = `#version 300 es
in vec2 aP; void main(){gl_Position=vec4(aP,0,1);}`;

export function createGL(canvas) {
  const gl = canvas.getContext('webgl2', { antialias: false });
  if (!gl) throw new Error('WebGL2 not available');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float not available');
  gl.fullVao = gl.createVertexArray();
  gl.bindVertexArray(gl.fullVao);
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.emptyVao = gl.createVertexArray();
  return gl;
}

function shader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    console.error(log, '\n', src.split('\n').map((l, i) => (i + 1) + ': ' + l).join('\n'));
    throw new Error(log);
  }
  return s;
}

export function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, shader(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, shader(gl, gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(p, 0, 'aP');
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  p.u = {};
  return p;
}

// Cached uniform location lookup.
export function U(gl, p, name) {
  if (!(name in p.u)) p.u[name] = gl.getUniformLocation(p, name);
  return p.u[name];
}

function params(gl, target) {
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}

// 2D float data texture (NEAREST, CLAMP). internal e.g. gl.RGBA32F / gl.R32F, format gl.RGBA / gl.RED.
export function dataTex(gl, w, h, data, internal, format) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, gl.FLOAT, data);
  params(gl, gl.TEXTURE_2D);
  t.w = w; t.h = h;
  return t;
}

// Renderable RGBA16F texture with its own framebuffer (t.fb).
export function rtTex(gl, w, h) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
  params(gl, gl.TEXTURE_2D);
  t.fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
  t.w = w; t.h = h;
  return t;
}

export function bindT(gl, p, name, unit, t, target) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(target || gl.TEXTURE_2D, t);
  gl.uniform1i(U(gl, p, name), unit);
}

// Draw a fullscreen triangle into `target` (an rtTex) or the canvas when null.
export function drawFull(gl, target, w, h) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fb : null);
  gl.viewport(0, 0, w, h);
  gl.bindVertexArray(gl.fullVao);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}
