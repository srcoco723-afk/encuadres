import{GUIA,LUZ}from'./guia.js';
// Ojo de fotógrafo: todo se calcula en el dispositivo, sin enviar ninguna imagen.
// 1) reconoce el escenario  2) mide luz y geometría  3) puntúa cientos de encuadres  4) explica los mejores
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v)), W=s=>s.split('|');

// ---------- Modelos ----------
const FILES=[['vision_wasm_internal.wasm',9574032],['det.tflite',4602795],['cls.tflite',5434517],['face.tflite',229746],['nima.tflite',6438558]];
let ai=null,loading=null;
export const load=(onProgress=()=>{})=>loading??=(async()=>{
  const total=FILES.reduce((a,f)=>a+f[1],0);let got=0;
  const buf=await Promise.all(FILES.map(async([n])=>{const r=await fetch('./ia/'+n);if(!r.ok)throw Error(n);const rd=r.body.getReader(),parts=[];
    for(;;){const{done,value}=await rd.read();if(done)break;parts.push(value);got+=value.length;onProgress(Math.min(1,got/total))}return new Uint8Array(await new Blob(parts).arrayBuffer())}));
  const v=await import('./ia/vision_bundle.mjs'),wasm=URL.createObjectURL(new Blob([buf[0]],{type:'application/wasm'}));
  const fs={wasmLoaderPath:new URL('./ia/vision_wasm_internal.js',import.meta.url).href,wasmBinaryPath:wasm},o=(b,x)=>({baseOptions:{modelAssetBuffer:b,delegate:'CPU'},runningMode:'IMAGE',...x});
  const det=await v.ObjectDetector.createFromOptions(fs,o(buf[1],{scoreThreshold:.35,maxResults:12}));
  const cls=await v.ImageClassifier.createFromOptions(fs,o(buf[2],{maxResults:12}));
  const face=await v.FaceDetector.createFromOptions(fs,o(buf[3],{minDetectionConfidence:.6}));
  const nima=await v.ImageClassifier.createFromOptions(fs,o(buf[4],{maxResults:10}));ai={det,cls,face,nima};return true})().catch(e=>{loading=null;throw e});

// ---------- Vocabulario ----------
// clase COCO: [con artículo, familia, importancia]
const N={};
for(const[k,t]of Object.entries({
 persona:'person:la persona',
 animal:'cat:el gato|dog:el perro|bird:el pájaro|horse:el caballo|sheep:la oveja|cow:la vaca|elephant:el elefante|bear:el oso|zebra:la cebra|giraffe:la jirafa',
 vehiculo:'bicycle:la bici|car:el coche|motorcycle:la moto|airplane:el avión|bus:el autobús|train:el tren|truck:el camión|boat:el barco',
 calle:'traffic light:el semáforo|fire hydrant:la boca de incendios|stop sign:la señal|parking meter:el parquímetro|bench:el banco|umbrella:el paraguas|kite:la cometa|skateboard:el monopatín|surfboard:la tabla de surf',
 comida:'bowl:el cuenco|banana:el plátano|apple:la manzana|sandwich:el bocadillo|orange:la naranja|broccoli:el brócoli|carrot:la zanahoria|hot dog:el perrito caliente|pizza:la pizza|donut:el dónut|cake:la tarta|cup:la taza|wine glass:la copa|bottle:la botella',
 interior:'chair:la silla|couch:el sofá|bed:la cama|dining table:la mesa|tv:la tele|refrigerator:la nevera|sink:el lavabo|oven:el horno|clock:el reloj',
 objeto:'potted plant:la planta|vase:el jarrón|book:el libro|teddy bear:el peluche|laptop:el portátil|backpack:la mochila|handbag:el bolso|suitcase:la maleta|sports ball:la pelota'})) for(const p of W(t)){const[a,b]=p.split(':');N[a]=[b,k]}
const IMP={persona:1,animal:1,vehiculo:.6,calle:.45,comida:.8,interior:.3,objeto:.55};
// clases ImageNet que delatan el lugar
const PLACE={
 costa:W('seashore|sandbar|promontory|breakwater|pier|beacon|coral reef|lakeside|catamaran|trimaran|yawl|schooner|dock|canoe|gondola|speedboat'),
 montana:W('alp|valley|cliff|volcano|geyser|mountain tent|cliff dwelling|ski'),
 edificio:W('church|palace|monastery|mosque|castle|bell cote|dome|triumphal arch|obelisk|stupa|viaduct|suspension bridge|steel arch bridge|library|planetarium|fountain|vault|tile roof|megalith|cinema|barn|boathouse|greenhouse|totem pole|water tower|patio|picket fence|stone wall'),
 calle:W('streetcar|traffic light|street sign|cab|parking meter|trolleybus|minibus|limousine|bakery|barbershop|bookshop|butcher shop|confectionery|grocery store|shoe shop|tobacco shop|toyshop|jinrikisha|school bus|motor scooter|moped|passenger car'),
 comida:W("plate|espresso|cup|pizza|cheeseburger|hotdog|ice cream|guacamole|consomme|trifle|carbonara|burrito|potpie|meat loaf|bagel|pretzel|French loaf|chocolate sauce|red wine|eggnog|coffee mug|Granny Smith|strawberry|orange|lemon|fig|pineapple|banana|jackfruit|custard apple|pomegranate|restaurant|soup bowl|hot pot|mashed potato|head cabbage|broccoli|cauliflower|zucchini|cucumber|artichoke|bell pepper|mushroom|dough|wok|frying pan|espresso maker|teapot"),
 flor:W('daisy|rapeseed|pot|vase|bee|monarch|cabbage butterfly|sulphur butterfly|lycaenid|ringlet|admiral|ladybug|dragonfly|damselfly|corn|acorn|buckeye|hip'),
 interior:W('studio couch|bookcase|dining table|wardrobe|desk|home theater|window shade|table lamp|lampshade|four-poster|quilt|rocking chair|folding chair|television|china cabinet|refrigerator|stove|dishwasher|washbasin|bathtub|shower curtain|entertainment center|sliding door|throne|altar|theater curtain|crib|cradle|pool table|barber chair|medicine chest|file|monitor|screen|desktop computer')};
const SITE={retrato:'Retrato',grupo:'Grupo de personas',animal:'Animal',costa:'Costa o agua',montana:'Montaña o paisaje abierto',edificio:'Arquitectura',calle:'Calle',comida:'Mesa y comida',flor:'Flores y naturaleza de cerca',interior:'Interior',noche:'Escena nocturna',paisaje:'Paisaje abierto',detalle:'Escena de cerca'};

// ---------- Nitidez ----------
// 0 nítida, 1 borrosa: mide cuánto detalle se pierde al desenfocar un poco más (método de Crété)
const bt=document.createElement('canvas'),bx=bt.getContext('2d',{willReadFrequently:true});
export const blurOf=(src,W,H,b={x:0,y:0,w:1,h:1},side=360)=>{const k=Math.min(1,side/Math.max(b.w*W,b.h*H)),w=Math.max(16,Math.round(b.w*W*k)),h=Math.max(16,Math.round(b.h*H*k));bt.width=w;bt.height=h;bx.imageSmoothingQuality='high';bx.drawImage(src,b.x*W,b.y*H,b.w*W,b.h*H,0,0,w,h);
  const d=bx.getImageData(0,0,w,h).data,L=new Float32Array(w*h);for(let i=0;i<L.length;i++)L[i]=.3*d[i*4]+.59*d[i*4+1]+.11*d[i*4+2];
  const dir=(s,ok)=>{let a=0,v=0;const B=new Float32Array(L.length);for(let i=0;i<L.length;i++)if(ok(i)){let t=0;for(let q=-4;q<5;q++)t+=L[i+q*s];B[i]=t/9}
    for(let i=0;i<L.length;i++)if(ok(i)&&ok(i-s)){const p=Math.abs(L[i]-L[i-s]),q=Math.abs(B[i]-B[i-s]);a+=p;v+=Math.max(0,p-q)}return a?(a-v)/a:1};
  return Math.max(dir(1,i=>{const x=i%w;return x>3&&x<w-4}),dir(w,i=>{const y=i/w|0;return y>3&&y<h-4}))};

// ---------- Mapas ----------
const blur=(a,w,h,r)=>{const o=new Float32Array(a.length),t=new Float32Array(a.length);
  for(let y=0;y<h;y++){let s=0,n=0;for(let x=-r;x<w;x++){if(x+r<w){s+=a[y*w+x+r];n++}if(x-r-1>=0){s-=a[y*w+x-r-1];n--}if(x>=0)t[y*w+x]=s/n}}
  for(let x=0;x<w;x++){let s=0,n=0;for(let y=-r;y<h;y++){if(y+r<h){s+=t[(y+r)*w+x];n++}if(y-r-1>=0){s-=t[(y-r-1)*w+x];n--}if(y>=0)o[y*w+x]=s/n}}return o};
const integral=(a,w,h)=>{const I=new Float64Array((w+1)*(h+1));for(let y=0;y<h;y++){let s=0;for(let x=0;x<w;x++){s+=a[y*w+x];I[(y+1)*(w+1)+x+1]=I[y*(w+1)+x+1]+s}}
  return(b)=>{const x0=Math.round(clamp(b.x,0,1)*w),y0=Math.round(clamp(b.y,0,1)*h),x1=Math.round(clamp(b.x+b.w,0,1)*w),y1=Math.round(clamp(b.y+b.h,0,1)*h);return x1<=x0||y1<=y0?0:I[y1*(w+1)+x1]-I[y0*(w+1)+x1]-I[y1*(w+1)+x0]+I[y0*(w+1)+x0]}};
const maps=c=>{const k=144/Math.max(c.width,c.height),w=Math.round(c.width*k),h=Math.round(c.height*k),t=document.createElement('canvas');t.width=w;t.height=h;
  const x=t.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';x.drawImage(c,0,0,w,h);const d=x.getImageData(0,0,w,h).data,n=w*h,L=new Float32Array(n),P=new Float32Array(n),Q=new Float32Array(n);
  let sum=0,sq=0,dark=0,hot=0,warm=0,col=0;
  for(let i=0;i<n;i++){const r=d[i*4],g=d[i*4+1],b=d[i*4+2],l=.3*r+.59*g+.11*b;L[i]=l;P[i]=(r-g)*.7;Q[i]=(r+g)/2-b;sum+=l;sq+=l*l;dark+=l<40;hot+=l>245;warm+=Q[i];col+=Math.max(r,g,b)-Math.min(r,g,b)}
  const mean=sum/n,sd=Math.sqrt(sq/n-mean*mean),ex=new Float32Array(n),ey=new Float32Array(n),e=new Float32Array(n);
  for(let y=1;y<h-1;y++)for(let q=1;q<w-1;q++){const i=y*w+q;ex[i]=Math.abs(L[i+1]-L[i-1]);ey[i]=Math.abs(L[i+w]-L[i-w]);e[i]=ex[i]+ey[i]}
  // cielo: zona lisa que baja desde el borde superior sin saltos de luz ni tonos de vegetación
  const sky=new Uint8Array(n);let skyN=0;for(let q=0;q<w;q++){let a=L[q],bad=a<(mean<75?12:45)?9:0;for(let y=0;y<h&&bad<2;y++){const i=y*w+q,g=d[i*4+1],green=g>d[i*4]+8&&g>d[i*4+2]+10;if(e[i]>30||Math.abs(L[i]-a)>26||green)bad++;else{sky[i]=1;skyN++;a+=(L[i]-a)*.25}}}
  // saliencia: lo que se separa de su entorno en luz, color y detalle
  const R=Math.round(Math.max(w,h)/7),bl=blur(L,w,h,R),bp=blur(P,w,h,R),bq=blur(Q,w,h,R),raw=new Float32Array(n);
  for(let i=0;i<n;i++)raw[i]=Math.hypot(L[i]-bl[i],2*(P[i]-bp[i]),1.4*(Q[i]-bq[i]))+.6*e[i];
  const sal=blur(raw,w,h,3);let mx=1e-6;for(const v of sal)mx=Math.max(mx,v);for(let i=0;i<n;i++)sal[i]=(sal[i]/mx)**1.4*(sky[i]?.45:1);
  // horizonte: borde horizontal que cruza casi todo el ancho
  let hz=null;for(let y=Math.round(h*.15);y<h*.88;y++){let m=0;for(let q=0;q<w;q++){let b=0;for(let z=-1;z<2;z++){const i=(y+z)*w+q;if(ey[i]>ex[i]*1.3)b=Math.max(b,ey[i])}if(b>18)m++}if(m/w>.68&&(!hz||m/w>hz.s))hz={y:(y+.5)/h,s:m/w}}
  const calm=new Float32Array(n),skyF=Float32Array.from(sky);for(let i=0;i<n;i++)calm[i]=e[i]<11?1:0;
  // simetría lateral
  let a=0,b=0,ab=0,aa=0,bb=0,m=0;for(let y=0;y<h;y++)for(let q=0;q<w>>1;q++){const u=L[y*w+q],v=L[y*w+w-1-q];a+=u;b+=v;aa+=u*u;bb+=v*v;ab+=u*v;m++}
  const sym=(ab-a*b/m)/Math.sqrt((aa-a*a/m)*(bb-b*b/m)+1e-6);let vx=0,vy=0;for(let i=0;i<n;i++){vx+=ex[i];vy+=ey[i]}
  return{w,h,L,P,Q,sal,e,skyMap:sky,sky:skyN/n,hz,sym,mean,sd,dark:dark/n,hot:hot/n,warm:warm/n,color:col/n,vert:vx/(vy+1),Is:integral(sal,w,h),Ie:integral(e,w,h),Il:integral(L,w,h),Ik:integral(skyF,w,h),Ic:integral(calm,w,h)}};
// zonas con más peso visual cuando no hay objetos reconocidos
const peaks=m=>{const s=blur(m.sal,m.w,m.h,Math.round(Math.max(m.w,m.h)/22)),out=[];for(let n=0;n<4;n++){let b=-1,p=0;for(let i=0;i<s.length;i++)if(s[i]>b){b=s[i];p=i}if(b<=0||(out.length&&b<out[0].v*.55))break;
  const x=(p%m.w+.5)/m.w,y=((p/m.w|0)+.5)/m.h;out.push({x:clamp(x-.09,0,.82),y:clamp(y-.09,0,.82),w:.18,h:.18,v:b,name:null,kind:'punto',imp:.42*(b/(out[0]?.v||b))});
  for(let i=0;i<s.length;i++)if(Math.hypot((i%m.w)/m.w-x,(i/m.w|0)/m.h-y)<.24)s[i]=0}return out};

// siluetas: zonas compactas cuyo color no aparece en los bordes laterales ni en el superior
const solids=m=>{const{w,h,L,P,Q}=m,S=[],n=w*h;for(let k=0;k<16;k++){const y=Math.round(k/15*(h*.92-1)),x=Math.round(k/15*(w-1));for(const i of[y*w+1,y*w+w-2,w+x])S.push([L[i],P[i],Q[i]])}
  const on=new Uint8Array(n),seen=new Uint8Array(n),out=[];let N=0;for(let i=0;i<n;i++){let b=1e9;for(const s of S){const z=Math.abs(L[i]-s[0])*.7+Math.abs(P[i]-s[1])*1.6+Math.abs(Q[i]-s[2]);if(z<b)b=z}if(b>34){on[i]=1;N++}}
  if(N/n>.6)return out;const ok=i=>on[i]&&on[i-1]&&on[i+1]&&on[i-w]&&on[i+w];
  for(let s=w;s<n-w;s++){if(seen[s]||!ok(s))continue;const st=[s];seen[s]=1;let c=0,x0=w,x1=0,y0=h,y1=0;while(st.length){const i=st.pop(),x=i%w,y=i/w|0;c++;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);for(const k of[i+1,i-1,i+w,i-w])if(k>w&&k<n-w&&!seen[k]&&ok(k)){seen[k]=1;st.push(k)}}
    const b={x:Math.max(0,x0-2)/w,y:Math.max(0,y0-2)/h};b.w=Math.min(1-b.x,(x1-x0+5)/w);b.h=Math.min(1-b.y,(y1-y0+5)/h);if(c/n>.012&&b.w*b.h<.6&&x0>2&&x1<w-3&&y0>2)out.push({...b,name:null,kind:'punto',solid:true,a:c/n,imp:clamp(.45+c/n*2,.5,.8)})}
  return out.sort((a,b)=>b.a-a.a).slice(0,3)};
const look=c=>{const m=maps(c),objs=[],vote={};let faces=[];
  if(ai){for(const d of ai.det.detect(c).detections){const g=d.categories[0],n=N[g.categoryName],b=d.boundingBox;if(!n)continue;const o={x:clamp(b.originX/c.width,0,1),y:clamp(b.originY/c.height,0,1),name:n[0],kind:n[1],p:g.score};
      o.w=Math.min(1-o.x,b.width/c.width);o.h=Math.min(1-o.y,b.height/c.height);const area=o.w*o.h;if(area<.0025)continue;o.imp=IMP[n[1]]*(.45+.55*g.score)*clamp(.45+Math.sqrt(area)*1.6,0,1.15);
      if(!objs.some(q=>q.name===o.name&&iou(q,o)>.5))objs.push(o)}
    faces=ai.face.detect(c).detections.map(f=>{const b=f.boundingBox;return{x:b.originX/c.width,y:b.originY/c.height,w:b.width/c.width,h:b.height/c.height}}).filter(f=>f.w*f.h>.002);
    for(const f of faces){const p=objs.filter(o=>o.kind==='persona'&&!o.head&&inside(f,o)>.6).sort((a,b)=>a.w*a.h-b.w*b.h)[0];if(p)p.head={x:f.x-f.w*.15,y:f.y-f.h*.45,w:f.w*1.3,h:f.h*1.55}}
    for(const f of faces)if(!objs.some(o=>o.kind==='persona'&&inside(f,o)>.6)){const o={x:clamp(f.x-f.w*.7,0,1),y:clamp(f.y-f.h*.5,0,1),name:'la persona',kind:'persona',imp:1};o.w=Math.min(1-o.x,f.w*2.4);o.h=Math.min(1-o.y,f.h*4);objs.push(o)}
    const cats=ai.cls.classify(c).classifications[0]?.categories||[];
    // el clasificador distingue mejor perros (151-268) y gatos (281-285) que el detector
    const dog=cats.reduce((a,k)=>a+(k.index>=151&&k.index<=268?k.score:0),0),cat=cats.reduce((a,k)=>a+(k.index>=281&&k.index<=285?k.score:0),0);
    if(Math.max(dog,cat)>.15)for(const o of objs)if(o.name==='el perro'||o.name==='el gato')o.name=dog>cat?'el perro':'el gato';
    for(const k of cats)for(const p in PLACE)if(PLACE[p].includes(k.categoryName))vote[p]=(vote[p]||0)+k.score}
  objs.sort((a,b)=>b.imp-a.imp);return{c,m,objs,faces,vote,blur:blurOf(c,c.width,c.height)}};
const inter=(a,b)=>Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
const inside=(a,b)=>inter(a,b)/(a.w*a.h||1), iou=(a,b)=>{const i=inter(a,b);return i/(a.w*a.h+b.w*b.h-i)};

// ---------- Escenario y luz ----------
const place=vs=>{const v={};for(const q of vs){for(const k in q.vote)v[k]=(v[k]||0)+q.vote[k]/vs.length;
    const ps=q.objs.filter(o=>o.kind==='persona'),big=Math.max(0,...ps.map(o=>o.h*Math.sqrt(o.w))),add=(k,n)=>v[k]=(v[k]||0)+n/vs.length;
    if(big>.3||q.faces.some(f=>f.h>.12))add(ps.length>2?'grupo':'retrato',.75);
    for(const o of q.objs){const a=Math.sqrt(o.w*o.h);if(o.kind==='animal')add('animal',a*1.5);if(o.kind==='comida')add('comida',a*.9);if(o.kind==='interior')add('interior',a*.5);if(o.kind==='vehiculo')add(o.name==='el barco'?'costa':'calle',a*.7);if(o.kind==='calle')add('calle',a*.8)}
    if(q.m.sky>.22&&Math.max(0,...Object.values(q.vote))<.15)add('paisaje',.16+q.m.sky*.25);if(q.m.sky>.12)for(const k of['interior','comida'])v[k]=(v[k]||0)*.6;}
  const m=vs.reduce((a,q)=>a+q.m.mean,0)/vs.length,[k,s]=Object.entries(v).sort((a,b)=>b[1]-a[1])[0]||['detalle',0];
  const dk=vs.reduce((a,q)=>a+q.m.dark,0)/vs.length,id=s<.12?'detalle':k;return{id:(m<62||(m<88&&dk>.35))&&!['retrato','grupo','comida','animal','flor'].includes(id)?'noche':id,s}};
const light=(m,sub)=>{let back=false;if(sub){const n=m.w*m.h,i=m.Il(sub),A=sub.w*sub.h*n,all=m.Il({x:0,y:0,w:1,h:1});back=i/A<(all-i)/Math.max(1,n-A)*.62&&m.hot>.004}
  const id=m.mean<62?'poca':back?'contra':m.warm>34&&m.mean<190?'calida':m.sd>66?'dura':m.sd<38?'suave':'normal';
  return{id,txt:{poca:'poca luz',contra:'contraluz',calida:'luz cálida',dura:'luz dura con sombras marcadas',suave:'luz suave y pareja',normal:'luz equilibrada'}[id]}};

// ---------- Reglas por escenario ----------
// far/mid/near: gusto por plano general, medio y detalle; r: formatos que mejor funcionan
const RULE={
 retrato:{far:.55,mid:1,near:.9,r:{'4:5':1,'3:4':.95,'9:16':.8,'1:1':.7}},grupo:{far:.9,mid:1,near:.4,r:{'4:3':1,'3:2':1,'4:5':.8}},
 animal:{far:.5,mid:1,near:.95,r:{'4:5':1,'1:1':.9,'3:2':.85}},costa:{far:1,mid:.9,near:.6,r:{'16:9':1,'3:2':1,'4:5':.9,'9:16':.75}},
 montana:{far:1,mid:.9,near:.6,r:{'16:9':1,'3:2':1,'4:5':.9}},paisaje:{far:1,mid:.9,near:.6,r:{'16:9':1,'3:2':1,'4:5':.9}},
 edificio:{far:1,mid:.9,near:.85,r:{'4:5':1,'3:4':1,'9:16':.9,'1:1':.85,'3:2':.85}},calle:{far:.9,mid:1,near:.75,r:{'4:5':1,'3:2':1,'9:16':.85}},
 comida:{far:.7,mid:1,near:1,r:{'4:5':1,'1:1':1,'3:4':.85}},flor:{far:.5,mid:.95,near:1,r:{'4:5':1,'1:1':.95,'3:2':.85}},
 interior:{far:1,mid:.9,near:.8,r:{'3:2':1,'4:5':.95,'1:1':.85}},noche:{far:1,mid:.95,near:.7,r:{'4:5':1,'16:9':.95,'3:2':.95}},detalle:{far:.8,mid:1,near:.95,r:{'4:5':1,'1:1':.95,'3:2':.95}}};
const RATIO={'1:1':1,'4:5':.8,'3:4':.75,'9:16':.5625,'3:2':1.5,'4:3':4/3,'16:9':16/9};
const WANT={Personas:['persona'],Comida:['comida']};

// simetría dentro del encuadre: lateral (y) o arriba-abajo (reflejos)
const mirror=(m,b,vert)=>{const x0=Math.round(b.x*m.w),y0=Math.round(b.y*m.h),w=Math.round(b.w*m.w),h=Math.round(b.h*m.h);let n=0,a=0,c=0,aa=0,cc=0,ac=0;
  for(let y=0;y<(vert?h>>1:h);y+=2)for(let x=0;x<(vert?w:w>>1);x+=2){const u=m.L[(y0+y)*m.w+x0+x],v=vert?m.L[(y0+h-1-y)*m.w+x0+x]:m.L[(y0+y)*m.w+x0+w-1-x];if(u===undefined||v===undefined)continue;n++;a+=u;c+=v;aa+=u*u;cc+=v*v;ac+=u*v}
  return(ac-a*c/n)/Math.sqrt((aa-a*a/n)*(cc-c*c/n)+1e-6)};
const LIKE={persona:'retrato',grupo:'grupo',animal:'animal'};
const recipe=(v,j,site)=>{const m=v.m,b=j.b,n=b.w*b.h*m.w*m.h,q=j.main,eb=m.Ie(b)||1;
  const f={type:j.type,ar:RATIO[j.ratio],k:q?.o.kind??null,px:q?.px??.5,py:q?.py??.5,fill:q?.fill??0,hy:j.hy,sky:m.Ik(b)/n,calm:m.Ic(b)/n,fg:clamp(m.Ie({...b,y:b.y+b.h*2/3,h:b.h/3})/eb,0,1),sym:mirror(m,b),symv:mirror(m,b,1),light:light(m,q&&q.o.kind!=='punto'?q.o:null).id};
  let best={fit:0,R:null};for(const s of new Set([site.id,LIKE[f.k]].filter(Boolean)))for(const R of GUIA[s]){if(!R.t.includes(f.type))continue;const p=R.r.split(' ').indexOf(j.ratio),fit=R.si(f)*(p<0?.72:1-p*.04);if(fit>best.fit)best={fit,R}}
  return best};
const judge=(v,b,ratio,site,goal,subs)=>{const m=v.m,why={},R=RULE[site.id],size=Math.max(b.w,b.h),area=b.w*b.h;
  const sAll=m.Is({x:0,y:0,w:1,h:1})||1,s=m.Is(b),dens=s/sAll/area; why.peso=clamp(Math.log2(dens)*.5+.35*(s/sAll),-.5,.75);
  // sujeto: entero, en buen sitio y con buen tamaño
  let main=null,best=-9,cut=0;
  for(const o of subs){const f=inside(o,b),person=o.kind==='persona',im=o.imp;if(f<.04)continue;
    const headIn=o.y>=b.y+b.h*.02,half=person&&headIn&&f>.5&&o.x>=b.x-.01&&o.x+o.w<=b.x+b.w+.01;
    // nunca partir una cabeza ni un animal
    if(person){const hd=o.head??{x:o.x+o.w*.2,y:o.y,w:o.w*.6,h:o.h*.2},q=inside(hd,b);if(q>.03&&q<.97)cut+=1.8*im}
    if(o.kind==='animal'&&f<.86)cut+=1.1*im;
    if((o.solid&&f>.15&&f<.985)||(o.kind==='vehiculo'&&o.w*o.h>.05&&f>.15&&f<.93))cut+=1.3;
    if(f<.94&&o.kind!=='punto')cut+=im*(half?.12:person?.95:.6)*(1-Math.abs(f-.5)*.6);
    if(f<.5)continue;
    const anchorY=person?o.y+o.h*.18:o.y+o.h/2,px=(o.x+o.w/2-b.x)/b.w,py=(anchorY-b.y)/b.h,fill=Math.max(o.w/b.w,o.h/b.h);
    const third=Math.min(Math.abs(px-1/3),Math.abs(px-2/3)),mid=Math.abs(px-.5),ty=person?Math.abs(py-1/3):Math.min(Math.abs(py-1/3),Math.abs(py-2/3),Math.abs(py-.5)+.04);
    const cen=mid<third&&(ratio==='1:1'||fill>.55||m.sym>.55),dx=cen?mid:third;const pos=Math.max(0,1-dx*4.5)*.6+Math.max(0,1-ty*4)*.4;
    const ideal=o.kind==='punto'?.35:fill<.16?fill*3:fill>.96?.35:fill>.35?1:.5+fill*1.4;const q=im*(pos*.75+ideal*.6);
    if(q>best){best=q;main={o,cen,fill,px,py,pos}}}
  why.sujeto=main?best*1.05:-.35;why.corte=-cut*1.1;
  // bordes limpios
  const t=.05,sides=[{...b,h:b.h*t,edge:b.y<.02},{...b,y:b.y+b.h*(1-t),h:b.h*t,edge:b.y+b.h>.98},{...b,w:b.w*t,edge:b.x<.02},{...b,x:b.x+b.w*(1-t),w:b.w*t,edge:b.x+b.w>.98}].map(q=>({d:m.Is(q)/t/(s||1),edge:q.edge})),e=sides.reduce((a,q)=>a+q.d,0)/4*(s||1);
  why.borde=-sides.reduce((a,q)=>a+(q.edge?0:Math.max(0,q.d-.85)),0)*.75;why.limpio=clamp(.45-.7*e/(s||1),-.7,.35);
  // remates cortados: hay cielo por encima, pero el borde superior pasa por mitad del edificio, árbol o montaña
  if(m.sky>.06&&b.y>.03){let n=0;const y=Math.round(b.y*m.h),x0=Math.round(b.x*m.w),x1=Math.round((b.x+b.w)*m.w);for(let x=x0;x<x1;x++)if(!m.skyMap[Math.min(m.h-1,y)*m.w+x]&&m.skyMap[Math.max(0,Math.round(y*.35))*m.w+x])n++;const q=n/Math.max(1,x1-x0);if(q>.02)why.remate=-(q<.92?.4+1.2*q:.25)}
  // horizonte
  let hy=null;if(m.hz){hy=(m.hz.y-b.y)/b.h;if(hy>.04&&hy<.96){const d=Math.min(Math.abs(hy-1/3),Math.abs(hy-2/3));why.horizonte=b.w>.5?(.34-d*2.2):0;if(m.sym>.7&&Math.abs(hy-.5)<.05)why.horizonte=.2}else hy=null}
  if(m.sym>.55&&Math.abs(b.x+b.w/2-.5)<.03)why.simetria=.4*m.sym;
  const type=size>.84?'far':size>.52?'mid':'near';
  why.plano=.55*(R[type]-.8)+.4*((R.r[ratio]??.6)-.85)+.14*Math.sqrt(area);
  // zona vacía o plana
  if(m.Ie(b)/(area*m.w*m.h)<5)why.plano-=.5;
  // interés elegido
  if(goal==='Para historias')why.plano+=ratio==='9:16'?.6:-.6;
  if(WANT[goal]&&main&&WANT[goal].includes(main.o.kind))why.sujeto+=.5;
  if(goal==='Detalles')why.plano+={near:.45,mid:.1,far:-.4}[type];
  if(goal==='Paisaje')why.plano+={near:-.3,mid:.05,far:.3}[type]+(RATIO[ratio]>=1.5?.12:0);
  if(goal==='Arquitectura')why.plano+=m.sym>.5?.1:0;
  return{score:Object.values(why).reduce((a,n)=>a+n,0),why,main,type,hy}};

// ---------- Palabras ----------
const PLANO={far:'plano general',mid:'plano medio',near:'detalle'};
const MOVE={retrato:'busca un fondo lejano y liso, y gira a la persona hacia la luz.',grupo:'sube a un escalón: desde arriba se ven todas las caras.',animal:'túmbate en el suelo; a su altura la foto cambia por completo.',costa:'baja hasta la orilla y dispara a ras de agua para captar reflejos.',montana:'busca una roca, un camino o una rama que lleve la vista al fondo.',paisaje:'busca un camino, una valla o un árbol cercano que lleve la vista al fondo.',edificio:'ponte justo en el eje de la fachada, o pégate a ella y mira hacia arriba.',calle:'colócate donde la calle se pierda a lo lejos y espera a que pase alguien.',comida:'acércate a una ventana y pon la luz a un lado del plato.',flor:'rodéala hasta tener la luz detrás: los pétalos se vuelven translúcidos.',interior:'dispara desde una puerta y úsala como marco.',noche:'busca un charco o un cristal que refleje las luces.',detalle:'prueba el mismo motivo desde arriba y desde muy abajo.'};

// ---------- Nota estética (NIMA) ----------
const SOFT=.58,nt=document.createElement('canvas');nt.width=nt.height=224;const nx=nt.getContext('2d',{willReadFrequently:true});
const beauty=(c,b)=>{nx.imageSmoothingQuality='high';nx.drawImage(c,b.x*c.width,b.y*c.height,b.w*c.width,b.h*c.height,0,0,224,224);let s=0,t=0;for(const k of ai.nima.classify(nt).classifications[0].categories){s+=k.score*(k.index+1);t+=k.score}return s/t};

// ---------- Búsqueda ----------
export const analyse=async(views,goal)=>{const vs=[];for(const c of views){vs.push(look(c));await new Promise(r=>setTimeout(r))}
  const site=place(vs);if(goal==='Comida'&&site.id==='detalle')site.id='comida';const all=[];
  const ratios=goal==='Para historias'?['9:16']:Object.keys(RATIO);
  vs.forEach((v,vi)=>{const A=v.c.width/v.c.height,subs=v.objs.filter(o=>o.imp>.18);
    const so=solids(v.m).filter(s=>!subs.some(o=>iou(o,s)>.35||inside(s,o)>.7));subs.push(...so);for(const p of peaks(v.m))if(!so.some(s=>inside(p,s)>.5))subs.push(p);
    // grupos de personas como un solo sujeto
    const ps=v.objs.filter(o=>o.kind==='persona'&&o.h>.12);if(ps.length>1){const x=Math.min(...ps.map(o=>o.x)),y=Math.min(...ps.map(o=>o.y));subs.push({x,y,w:Math.max(...ps.map(o=>o.x+o.w))-x,h:Math.max(...ps.map(o=>o.y+o.h))-y,name:'el grupo',kind:'grupo',imp:.95})}
    for(const ratio of ratios)for(const size of[1,.88,.75,.64,.54,.45]){const r=RATIO[ratio]/A,w=r>1?size:size*r,h=r>1?size/r:size;if(w<.3||h<.3)continue;const seen=new Set(),add=(x,y)=>{x=clamp(x,0,1-w);y=clamp(y,0,1-h);const key=Math.round(x*40)+','+Math.round(y*40);if(seen.has(key))return;seen.add(key);const b={x,y,w,h},j=judge(v,b,ratio,site,goal,subs);all.push({b,ratio,vi,...j})};
      for(let i=0;i<4;i++)for(let k=0;k<4;k++)add((1-w)*i/3,(1-h)*k/3);
      for(const o of subs){const cx=o.x+o.w/2,cy=o.kind==='persona'?o.y+o.h*.18:o.y+o.h/2;for(const fx of[1/3,.5,2/3])for(const fy of[1/3,.5,2/3])add(cx-w*fx,cy-h*fy)}
      if(v.m.hz)for(const f of[1/3,2/3])for(let i=0;i<3;i++)add((1-w)*i/2,v.m.hz.y-h*f)}});
  // elegir la mejor y luego alternativas distintas
  // la guía manda: cada propuesta tiene que encajar en una receta
  const sharp=Math.min(...vs.map(v=>v.blur));
  for(const a of all){const q=recipe(vs[a.vi],a,site);a.R=q.R;a.fit=q.fit;a.rule=a.score*.7+q.fit*1.1-(q.fit<.3?.6:0)-clamp(vs[a.vi].blur-sharp-.04,0,.4)*5}
  // finalistas variados, y nota del modelo entrenado con fotos valoradas por personas
  all.sort((a,b)=>b.rule-a.rule);const fin=[];for(const a of all){if(fin.length>=(views.length>1?28:20))break;if(!a.R)continue;if(fin.some(b=>b.vi===a.vi&&b.ratio===a.ratio&&iou(a.b,b.b)>.7)||fin.filter(b=>b.R===a.R).length>4)continue;fin.push(a)}
  if(!fin.length)return{scene:SITE[site.id]+'.',move:MOVE[site.id],shots:[],soft:sharp>SOFT};
  for(let i=0;i<fin.length;i++){const a=fin[i],v=vs[a.vi];a.ae=ai?beauty(v.c,a.b):0;a.blur=blurOf(v.c,v.c.width,v.c.height,a.b);if(i%4===3)await new Promise(r=>setTimeout(r))}
  const mu=fin.reduce((s,a)=>s+a.ae,0)/fin.length,sd=Math.sqrt(fin.reduce((s,a)=>s+(a.ae-mu)**2,0)/fin.length)||1;
  for(const a of fin)a.score=a.rule+.32*clamp((a.ae-mu)/Math.max(sd,.08),-2,2)-clamp(a.blur-sharp-.08,0,.4)*3;
  const pick=[],top=Math.max(...fin.map(a=>a.score)),good=fin.filter(a=>a.score===top||(a.score>=Math.max(.65,top*.42)&&a.fit>.35));
  while(pick.length<5){let b=null,bs=-9;for(const a of good){if(pick.includes(a))continue;let s=a.score;for(const p of pick){if(p.vi===a.vi){const q=iou(p.b,a.b);s-=q*1.5+(q>.62||(p.R===a.R&&q>.35)?9:0)}if(p.ratio===a.ratio)s-=.12;if(p.type===a.type)s-=.14;if(p.main&&a.main&&p.main.o===a.main.o)s-=.12;if(p.R===a.R)s-=.6}if(s>bs){bs=s;b=a}}
    if(!b||bs<-4)break;pick.push(b)}
  pick.sort((a,b)=>b.score-a.score);
  const lead=pick[0],L0=light(vs[lead.vi].m,lead.main?.o.kind!=='punto'?lead.main?.o:null),used={};
  const shots=pick.map(j=>{const v=vs[j.vi],R=j.R,L=light(v.m,j.main&&j.main.o.kind!=='punto'?j.main.o:null),A=v.c.width/v.c.height;let t=R.n;if(used[t])t+=RATIO[j.ratio]>1?', en horizontal':RATIO[j.ratio]<1?', en vertical':', en cuadrado';for(let n=2,b=t;used[t];n++)t=b+' '+n;used[t]=1;
    const tips=[R.how];if(A<1&&RATIO[j.ratio]>=1.5)tips.push('gira el móvil en horizontal');if(LUZ[L.id]&&R.n!=='Silueta')tips.push(LUZ[L.id]);
    return{view:j.vi+1,title:t,angle:R.ang+'. '+PLANO[j.type][0].toUpperCase()+PLANO[j.type].slice(1),ratio:j.ratio,x:j.b.x*100,y:j.b.y*100,w:j.b.w*100,h:j.b.h*100,how:tips.join('; ')+'.',why:R.why+'.',avoid:R.no,score:j.score,fit:j.fit,ae:j.ae}});
  const sub=vs[lead.vi].objs[0];
  return{scene:`${SITE[site.id]}${sub&&sub.imp>.4&&!['retrato','grupo'].includes(site.id)?', con '+(sub.kind==='persona'?'gente':sub.name):''}; ${L0.txt}.`,move:MOVE[site.id],shots,soft:sharp>SOFT,debug:{site,votes:vs.map(v=>v.vote),objs:vs.map(v=>v.objs.map(o=>o.name)),hz:vs.map(v=>v.m.hz),n:all.length,blur:vs.map(v=>+v.blur.toFixed(3))}}};
export{PLACE,beauty};
