// Unexecuted source preparation; parent must run this before admission.
import test from 'node:test';
import assert from 'node:assert/strict';
import {domainAnalyticFixtures} from './domains-per-side-analytic-fixtures-v1.mjs';
import {admitDomainAnalyticInput,auditDomainAnalyticResult} from './domains-per-side-analytic-oracle-v1.mjs';
const clone=x=>structuredClone(x);
function witness(input) {
  const gate=admitDomainAnalyticInput(input);
  // Synthetic witnesses test validator acceptance only, never native correctness.
  const rename=x=>(x+1)%gate.domain_count;
  return {schema:'domain-analytic-result-v1',role:'trueform',case_id:input.case_id,contract_id:input.contract_id,
    source:{vertices:clone(input.vertices),triangles:clone(input.triangles)},
    labels:gate.expected_labels.map(row=>row.map(rename)),domain_count:gate.domain_count,universe:rename(0)};
}
for(const input of domainAnalyticFixtures()) {
  test(input.case_id+' accepts bijective labels only',()=>{
    const good=witness(input);assert.equal(auditDomainAnalyticResult(input,good).quality_gate,'passed');
    const mutations=[
      result=>{result.universe=(result.universe+1)%result.domain_count;},
      result=>{result.labels[0].reverse();},
      result=>{result.labels=result.labels.map(row=>row.map(()=>0));},
      result=>{result.labels[0][0]=result.domain_count;},
      result=>{result.domain_count++;},
      result=>{result.source.triangles[0].reverse();},
      result=>{result.source.vertices[0][0]^=1;},
      result=>{result.labels.pop();},
      result=>{result.scale='giant';},
    ];
    mutations.forEach(mutate=>{const bad=clone(good);mutate(bad);assert.throws(()=>auditDomainAnalyticResult(input,bad));});
  });
  test(input.case_id+' rejects altered/open/duplicate input',()=>{
    for(const mutate of [x=>{x.triangles.pop();},x=>{x.triangles[0]=clone(x.triangles[1]);},
      x=>{x.vertices[0][0]^=1;},x=>{x.scale='huge';},x=>{x.case_id='arbitrary-custom';}]) {
      const bad=clone(input);mutate(bad);assert.throws(()=>admitDomainAnalyticInput(bad));
    }
  });
}
