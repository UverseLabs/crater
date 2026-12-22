import assert from 'node:assert/strict';

// Selection in the producer is not telemetry for external DLL allocations.
export function allocatorSelection(report) {
  const selected = report.allocator_selection;
  if (selected === undefined) return 'unrecorded';
  assert.ok(['rust-system', 'windows-mimalloc'].includes(selected),
    `unsupported simplification allocator selection: ${selected}`);
  return selected;
}

export function allocatorBuildFlag(selections) {
  assert.equal(selections.size, 1, 'allocator selection differs between lanes');
  const selected = [...selections][0];
  return selected === 'unrecorded'
    ? 'Allocator selection unrecorded; no allocator claim'
    : `Producer allocator selection: ${selected}`;
}
