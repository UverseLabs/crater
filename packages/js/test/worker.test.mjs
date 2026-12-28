import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as crater from '@uverse.dev/crater';
import { load } from '@uverse.dev/crater/sync';
import { toMeshData } from '@uverse.dev/crater/three';
import { shapes } from './shapes.mjs';

/** Runs the real worker file against a stand-in for the browser's Worker. */
const workers = [];
class StandIn {
  constructor() {
    this.seen = [];
    this.crashNext = false;
    this.terminated = false;
    workers.push(this);
  }
  async postMessage(message) {
    message = structuredClone(message);
    this.seen.push(message);
    await loaded;
    if (this.terminated) return;
    if (this.crashNext && 'id' in message) return this.onmessage({ data: { id: message.id, error: { message: 'boom', code: 'crashed' } } });
    globalThis.postMessage = (reply, transfer) => !this.terminated && this.onmessage({ data: structuredClone(reply, { transfer }) });
    await globalThis.onmessage({ data: message });
  }
  terminate() {
    this.terminated = true;
  }
}
globalThis.Worker = StandIn;
const loaded = import('@uverse.dev/crater/worker');
crater.configure({ worker: () => new StandIn() });

test('the worker gets a mesh once, and a new one after a crash or release', async () => {
  const [box, ball] = [toMeshData(shapes.box()), toMeshData(shapes.sphere())];
  const first = await crater.subtract(box, ball);
  assert.deepEqual(first, (await load()).subtract(box, ball));
  await crater.subtract(box, ball);
  const [worker] = workers;
  const sent = (index) => workers[index].seen.filter((message) => 'args' in message).map(({ args }) => args.slice(0, 2).filter((mesh) => mesh?.data).length);
  assert.deepEqual(sent(0), [2, 0]);
  await crater.release(box);
  await crater.subtract(box, ball);
  assert.deepEqual(sent(0), [2, 0, 1]);

  worker.crashNext = true;
  const both = await Promise.allSettled([crater.inspect(box), crater.inspect(ball)]);
  assert.ok(both.every(({ reason }) => reason.code === 'crashed'));
  assert.ok(worker.terminated);
  assert.deepEqual(await crater.subtract(box, ball), first);
  assert.equal(workers.length, 2);
  assert.deepEqual(sent(1), [2]);
  assert.throws(() => crater.configure({}), /before the first/);
});
