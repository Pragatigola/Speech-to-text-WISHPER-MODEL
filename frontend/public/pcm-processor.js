class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = [];
    this.size = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      this.buffer.push(new Float32Array(ch));
      this.size += ch.length;
      if (this.size >= 2048) {
        const out = new Float32Array(this.size);
        let o = 0;
        for (const b of this.buffer) { out.set(b, o); o += b.length; }
        this.port.postMessage(out);
        this.buffer = [];
        this.size = 0;
      }
    }
    return true;
  }
}
registerProcessor('pcm-processor', PCMProcessor);
