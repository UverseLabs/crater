@group(0) @binding(0) var<storage,read> fails:array<u32>;
@group(0) @binding(1) var<storage,read_write> record:array<u32>;
@compute @workgroup_size(1) fn finish(){if fails[0]!=0u {record[0]=12u;}}