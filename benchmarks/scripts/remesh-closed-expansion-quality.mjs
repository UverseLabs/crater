import {auditClosedExpansionMetrics} from './remesh-closed-expansion-metrics.mjs';
import {auditExactTriangleContacts} from './remesh-exact-triangle-contacts.mjs';
import {certifyDirectedSurfaceBound,replayDirectedSurfaceBound} from './remesh-exact-surface-bound.mjs';

// Fixed prospective ceilings. Neither the caller nor a failed output may retune them.
const surfaceBudgets=Object.freeze({maxDepth:8,maxNodes:200000,maxEvaluations:4000000,
 maxOrderingEvaluations:8000000,maxBoxEvaluations:8000000});
export function auditClosedExpansionQuality(source,output,length,{twoShells=false}={}) {
 const metrics=auditClosedExpansionMetrics(source,output,length,{twoShells});
 const result={schema:'closed-expansion-quality-gates-1',metrics,contacts:null,forward:null,reverse:null,
  quality_gates_pass:false,full_quality_admitted:false,timing_permitted:false,matrix_registration:false};
 // Invalid topology and metric failures are already sufficient to reject output.
 // Unexecuted gates stay null, not successful, and cannot establish equivalence.
 if(!metrics.metrics_pass)return {...result,reason:'exact component metric gate failed or inconclusive'};
 const contacts=auditExactTriangleContacts(output,{maxPairs:4000000});result.contacts=contacts;
 if(!contacts.completed||contacts.intersection_free!==true)return {...result,reason:'exact contact gate failed or inconclusive'};
 const tolerance=Math.fround(.05*length);
 result.forward=certifyDirectedSurfaceBound(source,output,tolerance,surfaceBudgets);
 result.reverse=certifyDirectedSurfaceBound(output,source,tolerance,surfaceBudgets);
 if(result.forward.proved)replayDirectedSurfaceBound(source,output,tolerance,result.forward);
 if(result.reverse.proved)replayDirectedSurfaceBound(output,source,tolerance,result.reverse);
 result.quality_gates_pass=result.forward.proved&&result.reverse.proved;
 return {...result,reason:result.quality_gates_pass?null:'exact continuous surface gate inconclusive'};
}
