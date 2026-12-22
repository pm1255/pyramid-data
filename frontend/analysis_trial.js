// Same validation experiment as pyramid.analysis_proxy._candidate.
// The caller supplies little-endian float64 arrays. No random draws or test
// examples are generated here. All state is private to the current trial.
function runTrial(data, probabilities) {
  'use strict';
  const {train_ids: ids, counts, steps, batch_size: batch, interval} = data;
  const positive = n => Number.isSafeInteger(n) && n > 0;
  if (![steps, batch, interval].every(positive) || !Number.isSafeInteger(steps * batch) ||
      !Array.isArray(ids) || !ids.length || !ids.every(k => typeof k === 'string') ||
      new Set(ids).size !== ids.length || !Array.isArray(counts) ||
      counts.length !== ids.length || !counts.every(positive)) {
    throw Error('训练片段、窗对数或训练预算无效');
  }
  if (!probabilities || typeof probabilities !== 'object' || Array.isArray(probabilities) ||
      Object.keys(probabilities).length !== ids.length ||
      !ids.every(k => Object.prototype.hasOwnProperty.call(probabilities, k))) {
    throw Error('采样概率须与训练片段一一对应');
  }
  const mass = ids.map(k => probabilities[k]);
  const sum = (a, b) => a + b;
  const total = counts.reduce(sum, 0);
  const norm = mass.reduce(sum, 0);
  if (!positive(total) || !mass.every(p => Number.isFinite(p) && p >= 0 && p <= 1) ||
      Math.abs(norm - 1) > 1e-9) throw Error('采样概率应为非负有限数且总和为 1');
  if (mass.some((p, i) => p / norm > counts[i] * (3 / total) * (1 + 1e-12))) {
    throw Error('每个窗对的采样概率不得超过均匀基线的 3 倍');
  }

  const input = 7, hidden = 16, output = 6;
  function decode(key, length) {
    if (typeof data[key] !== 'string') throw Error('缺少试训输入 ' + key);
    const binary = atob(data[key]);
    if (!binary.length || binary.length % 8 || (length !== undefined && binary.length !== 8 * length)) {
      throw Error('试训输入维度不匹配 ' + key);
    }
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; ++i) bytes[i] = binary.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const a = new Float64Array(binary.length / 8);
    for (let i = 0; i < a.length; ++i) {
      a[i] = view.getFloat64(8 * i, true);
      if (!Number.isFinite(a[i])) throw Error('试训输入包含非有限值 ' + key);
    }
    return a;
  }
  const x = decode('x', input * total), y = decode('y', output * total);
  const vx = decode('vx'), nVal = vx.length / input;
  if (!positive(nVal)) throw Error('验证集维度不匹配');
  const vy = decode('vy', output * nVal);
  const first = decode('first', (input + 1) * hidden);
  const last = decode('last', (hidden + 1) * output);
  const uniforms = decode('uniforms', steps * batch);
  if (!uniforms.every(p => p >= 0 && p < 1)) throw Error('抽样随机数应在 [0,1) 内');

  // Expand episode mass to windows in the supplied order. Match numpy's
  // cumsum followed by searchsorted(side="right"), including zero masses.
  const cdf = new Float64Array(total);
  let cumul = 0, at = 0;
  for (let i = 0; i < ids.length; ++i) {
    const perPair = mass[i] / norm / counts[i];
    for (let j = 0; j < counts[i]; ++j) cdf[at++] = (cumul += perPair);
  }
  for (let i = 0; i < total; ++i) cdf[i] /= cumul;
  function draw(u) {
    let lo = 0, hi = total;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (u < cdf[mid]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }

  // Each matrix's last row stores the bias. Both moment vectors start at zero
  // after warm-up. Accumulate both gradients before changing either matrix.
  function optimizer(weights) {
    const g = new Float64Array(weights.length);
    const m = new Float64Array(weights.length);
    const v = new Float64Array(weights.length);
    function update(step) {
      const b1 = 1 - .9 ** step, b2 = 1 - .999 ** step;
      for (let k = 0; k < weights.length; ++k) {
        m[k] = .9 * m[k] + .1 * g[k];
        v[k] = .999 * v[k] + .001 * (g[k] * g[k]);
        weights[k] -= .01 * (m[k] / b1) / (Math.sqrt(v[k] / b2) + 1e-8);
      }
      g.fill(0);
    }
    return {g, update};
  }
  const left = optimizer(first), right = optimizer(last);
  const h = new Float64Array(hidden), residual = new Float64Array(output);

  function forward(xx, yy, row) {
    for (let j = 0; j < hidden; ++j) {
      let z = 0;
      for (let k = 0; k < input; ++k) z += xx[row * input + k] * first[k * hidden + j];
      h[j] = Math.tanh(z + first[input * hidden + j]);
    }
    for (let k = 0; k < output; ++k) {
      let z = 0;
      for (let j = 0; j < hidden; ++j) z += h[j] * last[j * output + k];
      residual[k] = z + last[hidden * output + k] - yy[row * output + k];
    }
  }
  function accumulate(row) {
    forward(x, y, row);
    const scale = 2 / (batch * output);
    for (let k = 0; k < output; ++k) {
      residual[k] *= scale;
      right.g[hidden * output + k] += residual[k];
    }
    for (let j = 0; j < hidden; ++j) {
      let dh = 0;
      for (let k = 0; k < output; ++k) {
        dh += residual[k] * last[j * output + k];
        right.g[j * output + k] += h[j] * residual[k];
      }
      dh *= 1 - h[j] * h[j];
      for (let k = 0; k < input; ++k) left.g[k * hidden + j] += x[row * input + k] * dh;
      left.g[input * hidden + j] += dh;
    }
  }
  function validate() {
    let loss = 0;
    for (let i = 0; i < nVal; ++i) {
      forward(vx, vy, i);
      for (let k = 0; k < output; ++k) loss += residual[k] * residual[k];
    }
    if (!Number.isFinite(loss)) throw Error('试训损失非有限，请检查输入');
    return loss / (nVal * output);
  }

  const curve = [validate()];
  for (let step = 1; step <= steps; ++step) {
    for (let i = 0; i < batch; ++i) accumulate(draw(uniforms[(step - 1) * batch + i]));
    left.update(step);
    right.update(step);
    if (!(step % interval) || step === steps) curve.push(validate());
  }
  return {curve, validation_loss: curve[curve.length - 1]};
}
