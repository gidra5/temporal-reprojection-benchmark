struct Setup { now:mat4x4f, nowLo:mat4x4f, old:mat4x4f, oldLo:mat4x4f, fr:mat3x4f, rect:vec4i, mode:u32 }
@group(0) @binding(0) var<uniform> s:Setup;
@group(0) @binding(1) var<storage,read> targets:array<vec4f>;
@group(0) @binding(2) var<storage,read> centers:array<vec2u>;
@group(0) @binding(3) var<storage,read> hist:array<vec4f>;
@group(0) @binding(4) var<storage,read> ids:array<i32>;
@group(0) @binding(5) var<storage,read> normals:array<vec4f>;
struct Result { uv:vec2f, raw:u32, interpolation:u32, planeColor:f32, strictColor:f32, err3:f32, oldCoordValid:u32 }
@group(0) @binding(6) var<storage,read_write> results:array<Result>;
var<private> layer:i32;
fn proj(p:vec3f, m:mat4x4f, lo:mat4x4f)->vec2f{
 if s.mode==0u || s.mode==2u || s.mode==11u || s.mode==13u {
   let q=s.fr*(m*vec4f(p,1)).xyz;return q.xy/q.zw;
 }
 let pp=matmul_4x4(F64_4x4(m,lo),split_4(vec4f(p,1)));
 let q=matmul_3x4(F64_3x4(s.fr,mat3x4f()),F64_3(pp.hi.xyz,pp.lo.xyz));
 return merge_2(div_2(F64_2(q.hi.xy,q.lo.xy),F64_2(q.hi.zw,q.lo.zw)));
}
fn old(p:vec3f)->vec2f{return proj(p,s.old,s.oldLo);}
fn inside(uv:vec2f)->bool{return all(uv>=vec2f(s.rect.xy)) && all(uv<vec2f(s.rect.xy+s.rect.zw-1));}
fn index(q:vec2i)->i32{
 let xy=clamp(q-s.rect.xy,vec2i(0),s.rect.zw-1);
 return xy.x+s.rect.z*(xy.y+layer*s.rect.w);
}
fn sampleP(uv:vec2f)->vec3f{
 let i=vec2i(floor(uv));var t=fract(uv);
 if s.mode>=7u {t=t.yx;}
 let a=hist[index(i)];let b=hist[index(i+vec2i(1,0))];
 let c=hist[index(i+vec2i(0,1))];let d=hist[index(i+vec2i(1,1))];
 let weights=vec4f(1)/vec4f(a.w,b.w,c.w,d.w);
 let pos=mat4x3f(a.xyz*weights.x,b.xyz*weights.y,c.xyz*weights.z,d.xyz*weights.w);
 return bilinearInterpolation3(t,pos)*(1/bilinearInterpolation(t,weights));
}
struct Proposal{uv:vec2f,p:vec3f,dp:vec3f,d:f32}
fn reprojection(uv:vec2f,p:vec3f)->Proposal{
 let q=sampleP(uv);let dp=q-p;
 return Proposal(uv,q,dp,select(1e30,dot(dp,dp),inside(uv)));
}
fn shade(p:vec3f)->f32{return select(0.,1.,p.y>0.35);}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) tid:vec3u){
 let i=tid.x;if i>=arrayLength(&targets){return;}
 let p=targets[i].xyz;let id=bitcast<i32>(targets[i].w);let cuv=vec2f(centers[i]);
 layer=0;
 let residual=select(vec2f(0),proj(p,s.now,s.nowLo)-cuv,s.mode>=2u && s.mode!=11u && s.mode!=12u);
 let uv=old(p)-residual;let base=reprojection(uv,p);var best=base;
 if s.mode==4u||s.mode==6u||s.mode==8u||s.mode==10u{
   let alt=gradientReprojection(uv,p,base.dp);
   if alt.d<best.d {best=alt;}
 }
 if s.mode==5u||s.mode==6u||s.mode==9u||s.mode==10u{
   let alt=reprojection(old(base.p)-residual,p);if alt.d<best.d {best=alt;}
 }
 let radius=(s.now*vec4f(p,1)).z/960.;
 let norm=normals[id].xyz;
 var nearest=1e30;var reconstruction=1e30;var strictDist=1e30;var strictBilinear=0u;var raw=0u;var interpolated=0u;var pw=0.;var pc=0.;var sw=0.;var sc=0.;
 let b=vec2i(floor(best.uv));let phase=fract(best.uv);
 for(layer=0;layer<3;layer++){
   var safe=true;
   var weightedPosition=vec3f(0);var sumWeight=0.;
   for(var y=0;y<2;y++){for(var x=0;x<2;x++){
     let ph=select(phase.yx,phase,s.mode>=7u);
     let w=select(1.-ph.x,ph.x,x==1)*select(1.-ph.y,ph.y,y==1);
     let j=index(b+vec2i(x,y));
     if w>0 {
       if ids[j]==id && hist[j].w>0 {
         let h=w/hist[j].w;
         weightedPosition+=h*hist[j].xyz;sumWeight+=h;
       } else {safe=false;}
     }
   }}
   if inside(best.uv)&&sumWeight>0 { reconstruction=min(reconstruction,distance(select(weightedPosition/sumWeight,sampleP(best.uv),safe),p)); }
   if inside(best.uv)&&safe { strictDist=min(strictDist,distance(sampleP(best.uv),p)); }
   if inside(best.uv)&&sumWeight>0&&distance(select(weightedPosition/sumWeight,sampleP(best.uv),safe),p)<=radius {
     interpolated=1u;
   }
   if inside(best.uv)&&safe&&distance(sampleP(best.uv),p)<=radius {strictBilinear=1u;}
   for(var y=-2;y<=2;y++){for(var x=-2;x<=2;x++){
      let tap=b+vec2i(x,y);if any(tap<s.rect.xy)||any(tap>=s.rect.xy+s.rect.zw){continue;}
      let j=index(tap);if ids[j]!=id{continue;}
      let delta=hist[j].xyz-p;let dv=vec2f(tap)-best.uv;let w=exp(-.5*dot(dv,dv));
      nearest=min(nearest,length(delta));let signal=shade(hist[j].xyz);
      if length(delta)<=radius{raw=1u;sw+=w;sc+=w*signal;}
      if abs(dot(norm,delta))<=max(1e-4,2e-6*length(p)){pw+=w;pc+=w*signal;}
   }}
 }
 results[i]=Result(best.uv,raw,interpolated,nearest,reconstruction,strictDist,bitcast<u32>(radius));
}

