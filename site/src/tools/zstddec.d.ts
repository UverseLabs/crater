declare module 'three/examples/jsm/libs/zstddec.module.js' {
  export class ZSTDDecoder {
    init(): Promise<void>;
    decode(packed: Uint8Array, size?: number): Uint8Array;
  }
}
