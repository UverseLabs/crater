import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {validateCreaseCapture} from './crease-output-oracle.mjs';

const sha256=bytes=>createHash('sha256').update(bytes).digest('hex');
const fixtureNames=new Map([[1,'one'],[64,'sixty-four'],[1024,'thousand-twenty-four']]);
const roles={photonmesh:['boolcompute-cpu','BoolCompute'],meshlib:['meshlib','MeshLib']};

export function creaseResultFragment({reportBytes,reportEvidence,manifestBytes,metadata,engine,
  binarySha256,round}) {
  const report=JSON.parse(reportBytes);
  const manifestText=manifestBytes.toString('utf8').replaceAll('\r\n','\n').replaceAll('\r','\n');
  const manifest=JSON.parse(manifestText);
  const operation=manifest.operations?.feature_crease_edges;
  assert.equal(manifest.schema,'boolcompute-feature-workload-manifest-2');
  assert.equal(operation?.feature_id,'features.extraction');
  assert.equal(operation.output_validation.mode,'exact-output-sha256');
  assert.equal(operation.output_exact_hash_algorithm,'sha256-canonical-source-edge-pairs-le-v1');
  assert.equal(operation.output_hash_algorithm,'fnv1a64-canonical-source-edge-pairs-le-v1');
  assert.equal(operation.exactness_class,'topology-exact');
  assert.equal(operation.output_residency,'cpu');
  assert.equal(report.schema,'photonmesh-crease-screen-2');
  assert.equal(report.evidence_status,'development-not-certified');
  assert.equal(report.mode??'compact','compact');
  const [role,library]=roles[report.library]??[];
  assert.ok(role,'unsupported crease producer');
  assert.equal(engine.library,library);
  assert.equal(engine.device,'cpu');
  assert.equal(engine.threads,16);
  assert.deepEqual(metadata.engines.find(value=>value.id===engine.id),engine);
  assert.equal(metadata.dirty_worktree,false);
  assert.equal(engine.adapter_commit,metadata.boolcompute_commit);
  if(role==='boolcompute-cpu') {
    assert.equal(engine.commit,metadata.boolcompute_commit);
    assert.equal(report.source_state,`${metadata.boolcompute_commit}-clean`);
    assert.equal(report.mode,'compact');
  } else {
    assert.equal(report.library_revision,engine.commit);
    assert.equal(report.adapter_revision,metadata.boolcompute_commit);
    assert.equal(report.build_configuration,'Release');
    assert.deepEqual(engine.build_flags,[report.build_flags]);
  }
  assert.match(binarySha256,/^[0-9a-f]{64}$/);
  assert.match(reportEvidence,/^benchmarks\/results\/[a-zA-Z0-9_\/-]+\.json$/);
  assert.ok([0,1].includes(round));
  const fixture=fixtureNames.get(report.cubes);
  assert.ok(fixture);
  assert.equal(report.source_vertices,report.cubes*8);
  assert.equal(report.source_faces,report.cubes*12);
  assert.equal(report.crease_edges,report.cubes*12);
  assert.equal(report.samples,manifest.timing_protocol.warm_samples);
  assert.equal(report.warmup,manifest.timing_protocol.warmup_samples);
  assert.equal(report.outputs_checked,report.samples+report.warmup+1);
  assert.equal(report.warm_ms.length,report.samples);
  assert.ok([report.one_shot_ms,...report.warm_ms].every(value=>Number.isFinite(value)&&value>0));
  const capture=validateCreaseCapture(report,report.cubes);
  assert.equal(capture.output_count,report.crease_edges);
  const identity={
    protocol:manifest.identity_protocol,run_group_id:metadata.run_group_id,
    feature_id:operation.feature_id,case_id:`${operation.case_prefix}/${fixture}`,
    operation_id:'feature_crease_edges',
    input_exact_hash_algorithm:capture.input_exact_hash_algorithm,
    input_exact_hash:capture.input_exact_hash,
    input_canonical_exact_hash_algorithm:capture.input_canonical_exact_hash_algorithm,
    input_canonical_exact_hash:capture.input_canonical_exact_hash,
    input_hash_algorithm:capture.input_hash_algorithm,input_hash:capture.input_hash,
    input_scale_algorithm:capture.input_scale_algorithm,input_scale:capture.input_scale,
    input_scale_bits:capture.input_scale_bits,
    input_vertices:report.source_vertices,input_triangles:report.source_faces,
    equivalence_contract:operation.equivalence_contract,
    exactness_class:operation.exactness_class,output_residency:operation.output_residency,
    residency_contract:operation.residency_contract,
    output_hash_algorithm:capture.output_hash_algorithm,output_hash:capture.output_hash,
    output_exact_hash_algorithm:capture.output_exact_hash_algorithm,
    output_exact_hash:capture.output_exact_hash,output_count:capture.output_count,
    output_order:operation.output_count.order,workload_manifest_sha256:sha256(manifestText),
    seed:manifest.timing_protocol.seed,operations:operation.operations_per_sample,
    unique_operations:manifest.timing_protocol.unique_operations,
    exact_result_cache_allowed:manifest.timing_protocol.exact_result_cache_allowed,
  };
  return {
    schema:'boolcompute-feature-result-fragment-1',publication_metadata_complete:true,
    execution:{serialized:true,benchmark_processes:1,benchmark_agents:1,
      measured_samples:report.samples,warmup:report.warmup},
    ...(role==='boolcompute-cpu'?{boolcompute_source_state:report.source_state}:{}),
    producer_binding:{report_evidence:reportEvidence,report_sha256:sha256(reportBytes),binary_sha256:binarySha256,
      round,source_output_checks:report.outputs_checked},
    input_validation:{exact_hash_algorithm:capture.input_exact_hash_algorithm,
      exact_hash:capture.input_exact_hash,
      canonical_exact_hash_algorithm:capture.input_canonical_exact_hash_algorithm,
      canonical_exact_hash:capture.input_canonical_exact_hash,
      scale_algorithm:capture.input_scale_algorithm,scale:capture.input_scale,
      scale_bits:capture.input_scale_bits},
    matrix_identity:identity,matrix_engine:structuredClone(engine),
    matrix_lane:{
      id:`${role}/${identity.case_id}/r${round}`,engine_id:engine.id,role,
      status:'measured-valid',publishable:false,device:'cpu',cpu_assisted:false,
      exactness_class:identity.exactness_class,output_residency:identity.output_residency,
      observations:{input_import_ms:[],input_preparation_ms:[],
        one_shot_ms:[report.one_shot_ms],warm_operation_ms:[...report.warm_ms]},
      cache:{immutable_input_hits:0,exact_result_hits:0},
      validation:{passed:true,samples_checked:report.outputs_checked,
        canonical_output_hash:capture.output_hash,exact_output_sha256:capture.output_exact_hash,
        validation_output_kind:'source-crease-edge-pairs',captured_edges_checked:capture.output_count},
    },
  };
}
