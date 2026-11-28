struct Setup { now:mat4x4f, nowLo:mat4x4f, old:mat4x4f, oldLo:mat4x4f, fr:mat3x4f, rect:vec4i, mode:u32 }
@group(0) @binding(0) var<uniform> s:Setup;
@group(0) @binding(1) var<storage,read> targets:array<vec4f>;
@group(0) @binding(2) var<storage,read> centers:array<vec2u>;
@group(0) @binding(3) var<storage,read> hist:array<vec4f>;
@group(0) @binding(4) var<storage,read> ids:array<i32>;
@group(0) @binding(5) var<storage,read> normals:array<vec4f>;
struct Result { uv:vec2f, layers:u32, accepted:u32, light:f32, error:f32, reserved:f32, radius:f32 }
@group(0) @binding(6) var<storage,read_write> results:array<Result>;

fn matrixPixel(p:vec3f,m:mat4x4f,fr:mat3x4f)->vec2f {
 let q=fr*(m*vec4f(p,1)).xyz;
 return q.xy/q.zw;
}
fn historyTarget(current:vec3f,id:i32)->vec3f { return current; }
fn previous(p:vec3f)->vec2f {
 var fr=s.fr;
 FACE_CENTER
 if s.mode==4u {
   let d=p-s.nowLo[0].xyz;
   let n=s.oldLo;
   let a=vec2f(dot(d,n[0].xyz),dot(d,n[2].xyz));
   let b=vec2f(dot(d,n[1].xyz),dot(d,n[3].xyz));
   return (2*fr[2].xy+1)*a/(a+b)-0.5;
 }
 return matrixPixel(p,s.old,fr);
}
struct Sample { point:vec3f, light:f32, valid:bool }
fn sampleLayer(uv:vec2f,layer:i32,id:i32)->Sample {
 var q:Sample;
 if !all(uv>=vec2f(s.rect.xy)-0.5) || !all(uv<vec2f(s.rect.xy+s.rect.zw)-0.5) {return q;}
 let base=vec2i(floor(uv));let f=fract(uv);
 var total=0.;
 var points:array<vec3f,4>;
 var complete=true;
 for(var y=0;y<2;y++){for(var x=0;x<2;x++){
   let xy=base+vec2i(x,y)-s.rect.xy;
   let w=select(1.-f.x,f.x,x==1)*select(1.-f.y,f.y,y==1);
   if any(xy<vec2i(0)) || any(xy>=s.rect.zw){complete=false;continue;}
   let j=xy.x+s.rect.z*(xy.y+layer*s.rect.w);
   points[2*y+x]=hist[j].xyz;
   if w==0 {continue;}
   if ((ids[j]&65535)!=id || hist[j].w<=0) {complete=false;continue;}
   total+=w;q.point+=w*hist[j].xyz;
   q.light+=w*LIGHT_SIGNAL;
 }}
 if total>0 {
   q.valid=true;q.light/=total;q.point/=total;
   if complete {
     q.point=mix(mix(points[0],points[2],f.y),mix(points[1],points[3],f.y),f.x);
   }
 }
 return q;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) tid:vec3u){
 let i=tid.x;if i>=arrayLength(&targets){return;}
 let current=targets[i].xyz;let id=bitcast<i32>(targets[i].w);let p=historyTarget(current,id);
 let e=select(vec2f(0),matrixPixel(current,s.now,s.fr)-vec2f(centers[i]),s.mode>=1u && s.mode<=3u);
 let uv=previous(p)-e;
 let radius=(s.now*vec4f(current,1)).z/960.;
 var result=Result(uv,0u,0u,0.,1e30,normals[id].w,radius);
 for(var layer=0;layer<3;layer++){
   var best=sampleLayer(uv,layer,id);
   if !best.valid {continue;}
   var coord=uv;
   let dp=best.point-p;
   var proposal=uv;
   if s.mode==2u || s.mode==5u {
     let sx=sampleLayer(uv+vec2f(1,0),layer,id);
     let sy=sampleLayer(uv+vec2f(0,1),layer,id);
     if sx.valid && sy.valid {
       let x=sx.point-p;let y=sy.point-p;
       let a=dot(x,x);let b=dot(x,y);let c=dot(y,y);
       let det=a*c-b*b;
       if det>0 {
         let rhs=vec2f(dot(x,dp),dot(y,dp));
         proposal=uv+vec2f(c*rhs.x-b*rhs.y,a*rhs.y-b*rhs.x)/det;
       }
     }
   }
   if s.mode==3u || s.mode==6u {proposal=previous(best.point)-e;}
   if any(proposal!=uv) {
     let alt=sampleLayer(proposal,layer,id);
     if alt.valid && distance(alt.point,p)<distance(best.point,p) {best=alt;coord=proposal;}
   }
   let err=distance(best.point,p);
   if err<=radius {result.layers|=1u<<u32(layer);result.accepted=1u;}
   if err<result.error {result.error=err;result.uv=coord;result.light=best.light;}
 }
 results[i]=result;
}
