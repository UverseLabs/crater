import assert from 'node:assert/strict';
import test from 'node:test';
import {nativeSelection} from './adjacency-native-selection.mjs';

test('default retains both libraries and fixed reversed orders',()=>{
  const s=nativeSelection(['out','medium']);
  assert.deepEqual(s.nativeRoles,['trueform','meshlib']);
  assert.deepEqual(s.timingOrder,[['cpu','trueform','meshlib'],['meshlib','trueform','cpu']]);
});
test('explicit single-library custom scope retains its own paired CPU control',()=>{
  const s=nativeSelection(['out','custom','--custom-fixture-id','lion-static','--native-roles','trueform']);
  assert.equal(s.customId,'lion-static');
  assert.deepEqual(s.timingOrder,[['cpu','trueform'],['trueform','cpu']]);
  assert.deepEqual(nativeSelection(['out','small','--native-roles','meshlib,trueform']).timingOrder,
    [['cpu','trueform','meshlib'],['meshlib','trueform','cpu']]);
});
test('refuses unknown, repeated, empty and ambiguous scope settings',()=>{
  for(const args of [[],['out','custom'],['out','small','--custom-fixture-id','lion'],
    ['out','small','--native-roles',''],['out','small','--native-roles','trueform,trueform'],
    ['out','small','--native-roles','manifold'],['out','small','--unknown','trueform'],
    ['out','small','--native-roles','trueform','--native-roles','meshlib'],
    ['out','small','--native-roles']]) assert.throws(()=>nativeSelection(args));
});
