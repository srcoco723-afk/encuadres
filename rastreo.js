// Seguimiento de la escena para la guía. En vez de buscar solo el recuadro, reconoce muchos puntos de toda la
// escena y exige que se pongan de acuerdo en un mismo desplazamiento, escala y giro. Si no hay acuerdo, no señala.
const LONG=320,clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const cv=document.createElement('canvas'),cx=cv.getContext('2d',{willReadFrequently:true});
const gray=(src,W,H,long)=>{const k=long/Math.max(W,H),w=Math.round(W*k),h=Math.round(H*k);if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}cx.imageSmoothingQuality='medium';cx.drawImage(src,0,0,w,h);
  const d=cx.getImageData(0,0,w,h).data,g=new Float32Array(w*h);for(let i=0,j=0;i<g.length;i++,j+=4)g[i]=.3*d[j]+.59*d[j+1]+.11*d[j+2];return{g,w,h}};
const half=f=>{const w=f.w>>1,h=f.h>>1,g=new Float32Array(w*h);for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=2*y*f.w+2*x;g[y*w+x]=(f.g[i]+f.g[i+1]+f.g[i+f.w]+f.g[i+f.w+1])/4}return{g,w,h}};
// miniatura sin las diferencias suaves de luz: solo queda el dibujo de la escena
const thumb=f=>{const{w,h,g}=f,o=new Float32Array(w*h),R=3;for(let y=0;y<h;y++)for(let x=0;x<w;x++){let s=0,n=0;for(let b=Math.max(0,y-R);b<=Math.min(h-1,y+R);b++)for(let a=Math.max(0,x-R);a<=Math.min(w-1,x+R);a++){s+=g[b*w+a];n++}o[y*w+x]=clamp(g[y*w+x]-s/n,-40,40)}return{g:o,w,h}};
const bil=(f,x,y)=>{const i=Math.floor(x),j=Math.floor(y);if(i<0||j<0||i>=f.w-1||j>=f.h-1)return NaN;const a=x-i,b=y-j,k=j*f.w+i,g=f.g;return(g[k]*(1-a)+g[k+1]*a)*(1-b)+(g[k+f.w]*(1-a)+g[k+f.w+1]*a)*b};

// T: escala a=s·cos, b=s·sen y desplazamiento, en píxeles de una imagen de 320 de lado largo
const map=(T,x,y)=>[T.a*x-T.b*y+T.x,T.b*x+T.a*y+T.y];
const corners=(f,x0,y0,x1,y1,nx,ny,per,out)=>{const{w,h,g}=f,cw=(x1-x0)/nx,ch=(y1-y0)/ny;
  for(let cj=0;cj<ny;cj++)for(let ci=0;ci<nx;ci++){const c=[];for(let y=Math.max(6,Math.floor(y0+cj*ch));y<Math.min(h-6,y0+(cj+1)*ch);y+=2)for(let x=Math.max(6,Math.floor(x0+ci*cw));x<Math.min(w-6,x0+(ci+1)*cw);x+=2){let a=0,b=0,d=0;
      for(let v=-3;v<4;v++)for(let u=-3;u<4;u++){const i=(y+v)*w+x+u,p=g[i+1]-g[i-1],q=g[i+w]-g[i-w];a+=p*p;b+=p*q;d+=q*q}const e=(a+d-Math.sqrt((a-d)**2+4*b*b))/2;if(e>900)c.push([e,x,y])}
    c.sort((p,q)=>q[0]-p[0]);let n=0;for(const[,x,y]of c){if(n>=per)break;if(out.some(o=>Math.abs(o.x-x)+Math.abs(o.y-y)<7))continue;out.push({x,y});n++}}};

export const reference=(src,W,H,box)=>{const L=[gray(src,W,H,LONG*2)];while(L.length<4)L.push(half(L.at(-1)));const f=L[1],pts=[];
  const B={x:box.x*f.w,y:box.y*f.h,w:box.w*f.w,h:box.h*f.h};corners(f,B.x,B.y,B.x+B.w,B.y+B.h,6,6,1,pts);const inside=pts.length;corners(f,0,0,f.w,f.h,f.w>f.h?10:8,f.w>f.h?8:10,1,pts);pts.forEach((p,i)=>p.in=i<inside);
  let t=L[3];t=half(t);return{L,pts,B,w:f.w,h:f.h,thumb:thumb(t)}};

// trozo de la referencia tal como se vería con la transformación T
const patch=(ref,p,T,R,step)=>{const s=Math.hypot(T.a,T.b),lv=clamp(Math.round(1+Math.log2(step/s)),0,3),f=ref.L[lv],q=2**(1-lv),n=(2*R+1)**2,o=new Float32Array(n),ia=T.a/(s*s),ib=-T.b/(s*s);let i=0,m=0;
  for(let v=-R;v<=R;v++)for(let u=-R;u<=R;u++){const du=u*step,dv=v*step,X=(p.x+ia*du-ib*dv+.5)*q-.5,Y=(p.y+ib*du+ia*dv+.5)*q-.5,z=bil(f,X,Y);if(z!==z)return null;o[i++]=z;m+=z}
  m/=n;let e=0;for(i=0;i<n;i++){o[i]-=m;e+=o[i]*o[i]}if(e<n*6)return null;e=1/Math.sqrt(e);for(i=0;i<n;i++)o[i]*=e;return o};
const search=(f,o,R,X,Y,rad)=>{const n=o.length,{g,w,h}=f;let best=-1,bx=0,by=0;const x0=Math.max(R,Math.round(X)-rad),x1=Math.min(w-1-R,Math.round(X)+rad),y0=Math.max(R,Math.round(Y)-rad),y1=Math.min(h-1-R,Math.round(Y)+rad);
  for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){let s=0,ss=0,c=0,i=0;for(let v=-R;v<=R;v++){let k=(y+v)*w+x-R;for(let u=-R;u<=R;u++){const z=g[k++];s+=z;ss+=z*z;c+=z*o[i++]}}const e=ss-s*s/n;if(e<n*4)continue;const q=c/Math.sqrt(e);if(q>best){best=q;bx=x;by=y}}
  return{q:best,x:bx,y:by}};
const solve=(m,w)=>{let n=0,px=0,py=0,qx=0,qy=0;m.forEach((k,i)=>{const c=w?w[i]:1;n+=c;px+=c*k.p.x;py+=c*k.p.y;qx+=c*k.x;qy+=c*k.y});px/=n;py/=n;qx/=n;qy/=n;let a=0,b=0,d=0;m.forEach((k,i)=>{const c=w?w[i]:1,x=k.p.x-px,y=k.p.y-py,u=k.x-qx,v=k.y-qy;a+=c*(x*u+y*v);b+=c*(x*v-y*u);d+=c*(x*x+y*y)});if(d<1e-6)return null;a/=d;b/=d;return{a,b,x:qx-a*px+b*py,y:qy-b*px-a*py}};
const sane=T=>{if(!T)return false;const s=Math.hypot(T.a,T.b);return s>.4&&s<3.6&&Math.abs(Math.atan2(T.b,T.a))<.7};
const err=(T,k)=>{const x=T.a*k.p.x-T.b*k.p.y+T.x-k.x,y=T.b*k.p.x+T.a*k.p.y+T.y-k.y;return Math.hypot(x,y)};
let seed=7;const rnd=n=>{seed=(seed*1103515245+12345)&0x7fffffff;return seed%n};
// busca los puntos cerca de donde deberían estar y se queda con el movimiento en el que coincide la mayoría
const match=(ref,f,T,step,R,rad,tol,min)=>{const m=[];let seen=0;for(const p of ref.pts){const[X,Y]=map(T,p.x,p.y);const x=(X+.5)/step-.5,y=(Y+.5)/step-.5;if(x<R||y<R||x>f.w-1-R||y>f.h-1-R)continue;const o=patch(ref,p,T,R,step);if(!o)continue;seen++;const r=search(f,o,R,x,y,rad);if(r.q>min)m.push({p,x:(r.x+.5)*step-.5,y:(r.y+.5)*step-.5,q:r.q})}
  if(m.length<5)return null;let best=[];const n=m.length;const test=C=>{if(!sane(C))return;const g=m.filter(k=>err(C,k)<tol);if(g.length>best.length)best=g};
  // hipótesis sencillas: mismo giro y escala que antes, solo desplazado
  for(let i=0;i<Math.min(n,40);i++){const k=m[i],[X,Y]=map(T,k.p.x,k.p.y);test({a:T.a,b:T.b,x:T.x+k.x-X,y:T.y+k.y-Y})}
  for(let i=0;i<150;i++){const a=m[rnd(n)],b=m[rnd(n)];if(Math.hypot(a.p.x-b.p.x,a.p.y-b.p.y)<40)continue;test(solve([a,b]))}
  if(best.length<5)return null;let C=null;for(let i=0;i<3;i++){C=solve(best);if(!sane(C))return null;const g=m.filter(k=>err(C,k)<tol);if(g.length<5)return null;best=g}
  return{T:C,n:best.length,seen,rate:best.length/seen,m,in:best}};
const follow=(ref,F,T)=>{const c=match(ref,F[1],T,2,3,9,4,.7);if(!c||c.n<6||c.rate<.2)return null;const d=match(ref,F[0],c.T,1,4,3,2.6,.72);if(!d)return null;return d};
// lo reconoce en cualquier parte: compara el dibujo completo de la escena a varias escalas
const everywhere=(ref,t,scales)=>{const r=ref.thumb,out=[],{w,h,g}=t;for(const s of scales){const rw=r.w*s,rh=r.h*s,sm=new Float32Array(Math.ceil(rw)*Math.ceil(rh)),W=Math.ceil(rw),H=Math.ceil(rh);for(let y=0;y<H;y++)for(let x=0;x<W;x++){const z=bil(r,(x+.5)/s-.5,(y+.5)/s-.5);sm[y*W+x]=z===z?z:0}
    const need=.3*Math.min(w*h,W*H);let loc=[];for(let oy=-H+4;oy<h-4;oy++)for(let ox=-W+4;ox<w-4;ox++){const x0=Math.max(0,ox),x1=Math.min(w,ox+W),y0=Math.max(0,oy),y1=Math.min(h,oy+H),n=(x1-x0)*(y1-y0);if(n<need||x1<=x0||y1<=y0)continue;let ab=0,aa=0,bb=0;for(let y=y0;y<y1;y++){let i=y*w+x0,j=(y-oy)*W+x0-ox;for(let x=x0;x<x1;x++){const u=g[i++],v=sm[j++];ab+=u*v;aa+=u*u;bb+=v*v}}const q=ab/Math.sqrt(aa*bb+1)*(.75+.25*Math.min(1,n/(w*h*.7)));loc.push([q,ox,oy])}
    loc.sort((a,b)=>b[0]-a[0]);const k=[];for(const c of loc){if(k.length>=3)break;if(k.some(z=>Math.abs(z[1]-c[1])+Math.abs(z[2]-c[2])<4))continue;k.push(c)}for(const[q,ox,oy]of k)out.push({q,T:{a:s,b:0,x:ox*8*LONG/(LONG),y:oy*8}})}
  return out.sort((a,b)=>b.q-a.q)};
// cuánto se ha movido la cámara desde la imagen anterior
const shift=(p,t)=>{let best=-1,bx=0,by=0;const{w,h}=t,mx=w*.45|0,my=h*.45|0;for(let oy=-my;oy<=my;oy++)for(let ox=-mx;ox<=mx;ox++){let ab=0,aa=0,bb=0;for(let y=Math.max(0,oy);y<Math.min(h,h+oy);y++)for(let x=Math.max(0,ox);x<Math.min(w,w+ox);x++){const u=t.g[y*w+x],v=p.g[(y-oy)*w+x-ox];ab+=u*v;aa+=u*u;bb+=v*v}const q=ab/Math.sqrt(aa*bb+1);if(q>best){best=q;bx=ox;by=oy}}return{q:best,x:bx*8,y:by*8}};
const SC=[[1,1.15,.87],[1.35,.75,1.6],[1.9,2.3,.62]];

export const tracker=ref=>{let T={a:1,b:0,x:0,y:0},ok=false,prev=null,miss=0,turn=0,boost=0,boostN=0;
  const out=(d,f)=>{let{a,b,x,y}=d.T;
    // si el usuario se ha movido de sitio, lo cercano y lo lejano no van a la par: manda lo que hay dentro del recuadro
    const g=d.m.filter(k=>k.p.in&&k.q>.8&&err(d.T,k)<7);if(g.length>=6){const md=v=>v.sort((p,q)=>p-q)[v.length>>1];const P=g.map(k=>{const[X,Y]=map(d.T,k.p.x,k.p.y);return[k.x-X,k.y-Y]});x+=md(P.map(p=>p[0]));y+=md(P.map(p=>p[1]))}
    const s=Math.hypot(a,b),[X,Y]=map({a,b,x,y},ref.B.x+ref.B.w/2,ref.B.y+ref.B.h/2),w=ref.B.w*s/f.w,h=ref.B.h*s/f.h;return{x:(X+.5)/f.w,y:(Y+.5)/f.h,w,h,rot:Math.atan2(b,a),n:d.n,rate:d.rate}};
  return{usable:ref.pts.length>=16,
    // avisa de que el zoom de la cámara va a cambiar para no perder la escena
    zoom(k){boost=k;boostN=16},
    step(src,W,H){const f=gray(src,W,H,LONG),f2=half(f),f4=half(f2),t=thumb(half(f4)),F=[f,f2];const same=prev&&prev.w===t.w&&prev.h===t.h;if(prev&&!same){ok=false;miss=9}
      const cand=[];if(ok||miss<8)cand.push(T);
      if(boostN>0){boostN--;for(const k of[boost,Math.sqrt(boost)]){const x=f.w/2,y=f.h/2;cand.push({a:T.a*k,b:T.b*k,x:x+(T.x-x)*k,y:y+(T.y-y)*k})}}
      let best=null;const tryT=c=>{const d=follow(ref,F,c);if(d&&(!best||d.n*d.rate>best.n*best.rate))best=d};
      for(const c of cand)tryT(c);
      if((!best||best.rate<.45)&&same&&miss<8){const v=shift(prev,t);if(v.q>.35&&(v.x||v.y)){const c={...T,x:T.x+v.x,y:T.y+v.y};tryT(c);if(!best)T=c}}
      const firm=d=>d&&d.n>=9&&d.rate>=.3||d&&d.n>=20&&d.rate>=.22;
      if(!(ok&&best&&best.n>=7&&best.rate>=.25)&&!firm(best)){best=null;for(const c of everywhere(ref,t,SC[turn++%SC.length]).slice(0,4)){if(c.q<.2)break;const d=follow(ref,F,c.T);if(firm(d)&&(!best||d.n*d.rate>best.n*best.rate))best=d}}
      prev=t;if(!best){ok=false;miss++;return null}ok=true;miss=0;T=best.T;return out(best,f)}}};
