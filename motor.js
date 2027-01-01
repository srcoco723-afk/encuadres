import{GUIA,LUZ,COMPONENTES}from'./guia.js';
// Ojo de fotógrafo: todo se calcula en el dispositivo, sin enviar ninguna imagen.
// 1) reconoce el escenario  2) mide luz y geometría  3) puntúa cientos de encuadres  4) explica los mejores
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v)), W=s=>s.split('|');

// ---------- Modelos ----------
const FILES=[['vision_wasm_internal.wasm',9574032],['det.tflite',4602795],['cls.tflite',5434517],['face.tflite',229746],['nima.tflite',6438558],['zonas.tflite',4644482]];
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
  const nima=await v.ImageClassifier.createFromOptions(fs,o(buf[4],{maxResults:10}));const seg=await v.ImageSegmenter.createFromOptions(fs,o(buf[5],{outputCategoryMask:false,outputConfidenceMasks:true}));ai={det,cls,face,nima,seg};return true})().catch(e=>{loading=null;throw e});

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
// ---------- Zonas: qué es cada parte de la imagen ----------
const ADE=W('background|wall|building|sky|floor|tree|ceiling|road|bed|windowpane|grass|cabinet|sidewalk|person|earth|door|table|mountain|plant|curtain|chair|car|water|painting|sofa|shelf|house|sea|mirror|rug|field|armchair|seat|fence|desk|rock|wardrobe|lamp|bathtub|railing|cushion|base|box|column|signboard|chest|counter|sand|sink|skyscraper|fireplace|refrigerator|grandstand|path|stairs|runway|case|pool|pillow|screen|stairway|river|bridge|bookcase|blind|coffee|toilet|flower|book|hill|bench|countertop|stove|palm|kitchen|computer|swivel|boat|bar|arcade|hovel|bus|towel|light|truck|tower|chandelier|awning|streetlight|booth|television|airplane|dirt|apparel|pole|land|bannister|escalator|ottoman|bottle|buffet|poster|stage|van|ship|fountain|conveyer|canopy|washer|plaything|swimming|stool|barrel|basket|waterfall|tent|bag|minibike|cradle|oven|ball|food|step|tank|trade|microwave|pot|animal|bicycle|lake|dishwasher|screen|blanket|sculpture|hood|sconce|vase|traffic|tray|ashcan|fan|pier|crt|plate|monitor|bulletin|shower|radiator|glass|clock|flag');
// cuánto afea cada zona al aire libre (0 nada, 1 mucho); lo que no está en la lista son objetos sueltos: 0.85
const FEO={sky:0,tree:0,palm:0,mountain:0,person:0,water:0,sea:0,rock:0,sand:0,river:0,hill:0,flower:0,waterfall:0,lake:0,boat:0,ship:0,tower:0,bridge:0,fountain:0,sculpture:0,skyscraper:0,animal:0,flag:0,pier:0,building:.2,house:.15,field:.08,grass:.15,plant:.12,path:.15,earth:.25,land:.25,road:.45,sidewalk:.4,dirt:.25,'dirt track':.25,stairs:.2,stairway:.2,column:.2,bench:.2,'swimming pool':.1,bicycle:.1,streetlight:.35,car:.5,van:.6,truck:.6,bus:.35,windowpane:.2,wall:.75,fence:.9,railing:.8};
const URBE=W('wall|building|house|windowpane|door|column|stairs|stairway|road|sidewalk|car|van|bus|truck|signboard|awning|streetlight|railing|booth|person');
const SOLO={palm:['la palmera','arbol'],tree:['el árbol','arbol'],tower:['la torre','torre'],skyscraper:['el rascacielos','torre'],boat:['el barco','barco'],ship:['el barco','barco'],sculpture:['la escultura','torre'],fountain:['la fuente','torre']};
const MOLESTA={wall:'el muro',fence:'la valla',railing:'la barandilla',bannister:'la barandilla',car:'los coches',van:'los coches',truck:'los coches',road:'el suelo',pole:'los postes',streetlight:'los postes',awning:'el toldo',canopy:'el toldo',signboard:'los carteles',ashcan:'la papelera',box:'las cajas',ceiling:'el techo',floor:'el suelo',chair:'las sillas'};
// parte de lo que afea (muro, valla...) que cae dentro de un recuadro
const MOLESTA_ID=(id,L,name)=>(b,w,h)=>{let t=0,n=0;for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(MOLESTA[ADE[id[i]]]!==name)continue;t++;if(x>=b.x*w&&x<(b.x+b.w)*w&&y>=b.y*h&&y<(b.y+b.h)*h)n++}return t?n/t:0};
// objetos que invaden el cielo con cualquier luz: distintos del cielo a su altura, de borde marcado (las nubes lo tienen suave)
// y pegados a un borde de la imagen. También losas lisas (toldos, muros, sombrillas) aunque lleguen al suelo.
const NATURAL=new Set(W('water|sea|sand|river|lake|field|grass|road|earth|land|dirt|person|animal|building|house|floor'));
// forma real de un motivo: dónde empieza y acaba de verdad, y hasta dónde llega la copa
const forma=(mk,w,h)=>{let N=0;const X=new Float32Array(w),Y=new Float32Array(h);for(let i=0;i<mk.length;i++)if(mk[i]){N++;X[i%w]++;Y[i/w|0]++}
  const q=(a,f)=>{let s=0;for(let i=0;i<a.length;i++){s+=a[i];if(s>=f*N)return i}return a.length-1},x0=q(X,.008),x1=q(X,.992)+1,y0=q(Y,.006),y1=q(Y,.992)+1,top=Math.max(...Y);let c=y0;for(let y=y0;y<y1;y++)if(Y[y]>top*.55)c=y;
  return{x:x0/w,y:y0/h,w:(x1-x0)/w,h:(y1-y0)/h,copa:(c+1)/h,area:N/(w*h),I:integral(mk,w,h),toca:x0<2?-1:x1>w-3?1:0}};
const intrusos=(m,id,SK,sky,U,As,line)=>{const{w,h,L,P,Q,e}=m,n=w*h,med=a=>a.sort((x,y)=>x-y)[a.length>>1],solo=i=>SOLO[ADE[id[i]]];
  // color del cielo en cada altura
  const M=[];for(let y=0;y<h;y++){const c=[];for(let v=Math.max(0,y-3);v<=Math.min(h-1,y+3);v++)for(let x=0;x<w;x+=2){const i=v*w+x;if(id[i]===SK&&e[i]<14)c.push(i)}if(c.length<8){M.push(M.at(-1)||null);continue}c.sort((a,b)=>L[a]-L[b]);const t=c.slice(c.length*.45|0,(c.length*.9|0)+1),av=A=>t.reduce((s,i)=>s+A[i],0)/t.length;M.push([av(L),av(P),av(Q)])}
  for(let y=h-1;y>=0;y--)M[y]??=M[y+1]||[200,0,0];
  const tl=[];for(let i=0;i<n;i+=3)if(solo(i))tl.push(L[i]);const tree=tl.length>20?med(tl):-99;
  const dif=i=>{const s=M[i/w|0];return Math.abs(L[i]-s[0])*.8+Math.abs(P[i]-s[1])*1.5+Math.abs(Q[i]-s[2])},on=new Uint8Array(n);
  for(let i=0;i<n;i++){const k=ADE[id[i]];if(dif(i)<30||NATURAL.has(k))continue;if(solo(i)&&!(L[i]>tree+45&&e[i]<16&&Math.abs(P[i])<12))continue;on[i]=1}
  const seen=new Uint8Array(n);let total=0;for(let s=0;s<n;s++){if(!on[s]||seen[s])continue;const st=[s],cc=[];seen[s]=1;let x0=w,x1=0,y1=0,edge=0,rim=0,hard=0,leaf=0;
    while(st.length){const i=st.pop(),x=i%w,y=i/w|0;cc.push(i);x0=Math.min(x0,x);x1=Math.max(x1,x);y1=Math.max(y1,y);if(x<1||x>w-2)edge|=1;if(y<1)edge|=2;for(const k of[x?i-1:-1,x<w-1?i+1:-1,i-w,i+w]){if(k<0||k>=n)continue;if(on[k]){if(!seen[k]){seen[k]=1;st.push(k)}}else if(solo(k))leaf++;else{rim++;if(Math.max(e[k],e[i])>32)hard++}}}
    if(!edge||cc.length<n*.0015||hard<rim*.55)continue;const ml=med(cc.map(i=>L[i])),me=med(cc.map(i=>e[i])),sat=Math.abs(med(cc.map(i=>P[i])))+Math.abs(med(cc.map(i=>Q[i])))*.5;
    if(tree>-9&&leaf>(rim+leaf)*.3&&Math.abs(ml-tree)<30)continue;                       // hojas sueltas del propio árbol
    const slab=me<5&&ml>58&&sat<20&&x1-x0<w*.85,high=y1<line-h*.03&&cc.length<n*.3;if(!slab&&!high)continue;
    // se ensancha un poco para cubrir el borde
    for(const i of cc)for(let v=-2;v<3;v++)for(let u=-2;u<3;u++){const x=i%w+u,y=(i/w|0)+v,k=y*w+x;if(x<0||y<0||x>=w||y>=h||As[k])continue;if(solo(k)&&L[k]<tree+25&&!on[k])continue;As[k]=1;U[k]=1;sky[k]=0;total++;if(on[k]&&solo(k))id[k]=0}}
  return total};
// ---------- Interiores: qué merece la foto y qué es relleno ----------
const FEOI={wall:.1,ceiling:.45,floor:.55,chair:.5,table:.25,cabinet:.35,wardrobe:.35,door:.35,desk:.35,computer:.6,windowpane:.1,painting:0,poster:.1,flower:0,plant:0,tree:0,palm:0,lamp:0,chandelier:0,light:0,fireplace:0,sculpture:0,sofa:.15,bed:.15,curtain:.12,bookcase:.1,shelf:.2,armchair:.15,mirror:.15,rug:.3,cushion:.1,vase:0,person:0,animal:0,box:.9,basket:.4,television:.45,food:0,bottle:.3};
const PROTA={painting:'cuadro',poster:'cuadro',flower:'planta',plant:'planta',tree:'planta',palm:'planta',lamp:'lampara',chandelier:'lampara',fireplace:'chimenea',sculpture:'escultura',sofa:'sofa',bed:'cama'};
// lo que nunca puede colarse en una foto de interior
const DELANTE=['chair','swivel','stool','seat','computer','box','basket','bag','ashcan','bench','ottoman','coffee','television'];
const tapaderas=(m,K,prot)=>{const{w,h,L,P,Q}=m,n=w*h,H=new Uint8Array(n),q=[],sil=((m.part.chair||0)+(m.part.stool||0)+(m.part.swivel||0))>.02;let a=[],b=[],c=[];const cand=new Uint8Array(n),visto=new Uint8Array(n);for(let i=0;i<n;i++)cand[i]=DELANTE.includes(K(i))||sil&&['table','desk'].includes(K(i))?1:0;for(let s=0;s<n;s++){if(!cand[s]||visto[s])continue;const st=[s],cc=[];visto[s]=1;while(st.length){const i=st.pop(),x=i%w;cc.push(i);for(const k of[x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])if(k>=0&&k<n&&cand[k]&&!visto[k]){visto[k]=1;st.push(k)}}if(cc.length<n*.002)for(const i of cc)cand[i]=0}
  for(let i=0;i<n;i++)if(cand[i]){H[i]=1;q.push(i);a.push(L[i]);b.push(P[i]);c.push(Q[i])}if(!q.length)return H;
  const md=v=>v.sort((x,y)=>x-y)[v.length>>1],M=[md(a),md(b),md(c)],es=i=>prot.some(o=>o.mk[i]);
  // el modelo deja fuera trozos de respaldo: se sigue el mismo color unos píxeles más
  let cap=q;for(let s=0;s<w*.07;s++){const nx=[];for(const i of cap){const x=i%w;for(const k of[x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])if(k>=0&&k<n&&!H[k]&&!es(k)&&Math.abs(L[k]-M[0])<16&&Math.abs(P[k]-M[1])<9&&Math.abs(Q[k]-M[2])<9){H[k]=1;nx.push(k)}}cap=nx}
  for(let s=0;s<2;s++){const C=H.slice();for(let i=0;i<n;i++)if(C[i]){const x=i%w;if(x)H[i-1]=1;if(x<w-1)H[i+1]=1;if(i>=w)H[i-w]=1;if(i<n-w)H[i+w]=1}}
  return H};
// el modelo a veces llama "pared" al árbol: una pared es lisa, así que lo alto, lleno de detalle y en punta es un árbol
const PARED=new Set(['wall','mirror','person','flower','plant','tree','palm','sculpture','fan','box','light','ceiling','cabinet','door','curtain','shelf','windowpane','tower','animal','fountain','flag','vase','lamp']);
const arbolEnPared=(m,id,objs)=>{const{w,h,e,P,Q}=m,n=w*h,lim=Math.max(4,11*Math.min(1,m.mean/70)),T=new Uint8Array(n),D=new Uint8Array(n),B=new Uint8Array(n),R=Math.max(2,Math.round(w*.024)),gente=objs.some(o=>o.kind==='persona'&&o.p>.4);
  for(let i=0;i<n;i++)if(e[i]>lim&&PARED.has(ADE[id[i]])&&!(gente&&ADE[id[i]]==='person'))T[i]=1;const I=integral(T,w,h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const a=Math.max(0,x-R),b=Math.min(w,x+R+1),c=Math.max(0,y-R),d=Math.min(h,y+R+1);if(T[y*w+x]&&I({x:a/w,y:c/h,w:(b-a)/w,h:(d-c)/h})>(b-a)*(d-c)*.72)D[y*w+x]=1}
  const cx=new Int32Array(w),cy=new Int32Array(h);let q=0;for(let i=0;i<n;i++)if(ADE[id[i]]==='painting'){cx[i%w]++;cy[i/w|0]++;q++}const tramo=v=>{let a=v.indexOf(Math.max(...v)),b=a;const u=v[a]*.3;while(a>0&&v[a-1]>u)a--;while(b<v.length-1&&v[b+1]>u)b++;return[a,b]},[X0,X1]=tramo(cx),[Y0,Y1]=tramo(cy),enCuadro=i=>q>n*.03&&i%w>=X0-2&&i%w<=X1+2&&(i/w|0)>=Y0-2&&(i/w|0)<=Y1+2;
  let hay=false;for(let s=0;s<n;s++){if(!D[s]||B[s])continue;const st=[s],px=[];B[s]=1;let x0=w,x1=0,y0=h,y1=0;while(st.length){const i=st.pop(),x=i%w,y=i/w|0;px.push(i);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);for(const k of[x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])if(k>=0&&k<n&&D[k]&&!B[k]){B[k]=1;st.push(k)}}
    if(px.length<n*.012)continue;
    // se recortan los hilos de los lados (molduras, bordes de muebles) y se mira la forma de lo que queda
    const X=new Int32Array(w);let mx=0,c=0;for(const i of px)if(++X[i%w]>mx){mx=X[i%w];c=i%w}let a0=c,b0=c;while(a0>x0&&X[a0-1]>=mx*.24)a0--;while(b0<x1&&X[b0+1]>=mx*.24)b0++;for(let k=px.length;k--;){const x=px[k]%w;if(x<a0||x>b0)px.splice(k,1)}
    y0=h;y1=0;for(const i of px){const y=i/w|0;y0=Math.min(y0,y);y1=Math.max(y1,y)}
    const W=b0-a0+1,H=y1-y0+1;if(px.length<n*.012||H<h*.12||H<W*.9||px.length<W*H*.42)continue;let a=0,b=0;for(const i of px){const f=((i/w|0)-y0)/H;if(f<.33)a++;else if(f>.6&&f<.93)b++}if(a>b*.8||px.filter(enCuadro).length>px.length*.35)continue;const tipo=k=>px.reduce((s,i)=>s+(ADE[id[i]]===k),0)/px.length;if(tipo('mirror')>.5||tipo('lamp')>.35||px.reduce((s,i)=>s+Math.hypot(P[i],Q[i]),0)/px.length>40||tipo('cabinet')+tipo('door')+tipo('windowpane')+tipo('shelf')>.4)continue;const t=ADE.indexOf('tree');for(const i of px)id[i]=t;hay=true}return hay};
const estancia=(m,id,vote,objs,red)=>{const{w,h,L,P,Q,e}=m,n=w*h,U=new Float32Array(n),K=i=>ADE[id[i]],prot=[],seen=new Uint8Array(n);
  for(let i=0;i<n;i++)U[i]=Math.max(FEOI[K(i)]??.35,L[i]<Math.min(26,m.mean*.35)?.5:0);
  for(let s=0;s<n;s++){const G=PROTA[K(s)];if(!G||seen[s])continue;const st=[s],px=[];seen[s]=1;while(st.length){const i=st.pop(),x=i%w;px.push(i);for(const k of[x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])if(k>=0&&k<n&&!seen[k]&&PROTA[K(k)]===G){seen[k]=1;st.push(k)}}
    const big={sofa:.07,cama:.1,cuadro:.02,lampara:.006,planta:.007}[G]||.014;if(px.length<n*big)continue;let l=0,c=0,gr=0;for(const i of px){l+=L[i];c+=Math.abs(P[i])+Math.abs(Q[i]);gr+=P[i]}l/=px.length;c/=px.length;gr/=px.length;if(l<Math.min(38,m.mean*.6)||G==='cuadro'&&(l<m.mean*.85||l<Math.min(50,m.mean*.9)))continue;
    const mk=new Uint8Array(n);for(const i of px)mk[i]=1;let F=forma(mk,w,h);
    if(G==='cuadro'){// el modelo alarga el cuadro con lo que tiene debajo: se queda el rectángulo
      const X=new Int32Array(w),Y=new Int32Array(h);for(const i of px){X[i%w]++;Y[i/w|0]++}const mX=Math.max(...X)*.5,mY=Math.max(...Y)*.55;for(const i of px)if(X[i%w]<mX||Y[i/w|0]<mY)mk[i]=0;
      // un escalón brusco en la anchura marca dónde acaba de verdad
      const R=new Int32Array(h);for(let i=0;i<n;i++)if(mk[i])R[i/w|0]++;const mid=Math.round((F.y+F.h/2)*h);let y0=0,y1=h,pie=.02;for(let y=mid;y<h-2;y++)if(R[y+2]<R[y]*.88&&R[y]){y1=y+1;pie=.006;break}for(let y=mid;y>1;y--)if(R[y-2]<R[y]*.8&&R[y]){y0=y-1;break}
      for(let i=0;i<n;i++)if((i/w|0)<y0||(i/w|0)>=y1)mk[i]=0;F=forma(mk,w,h);const g=.02,x=Math.max(0,F.x-g),y=Math.max(0,F.y-g);F={...F,w:Math.min(1,F.x+F.w+g)-x,h:Math.min(1,F.y+F.h+pie)-y,x,y}}
    if(G==='planta'){// el modelo suele perder la punta y los lados: se completa siguiendo el detalle sobre la pared lisa
      const an=red?.03:.16,lx=(F.x-F.w*an)*w,rx=(F.x+F.w*(1+an))*w,ty=(F.y-F.h)*h,mx=(F.x+F.w/2)*w,ancho=Y=>F.w*w*(.66-.5*clamp((F.y*h-Y)/(F.h*h*.6),0,1)),q=[...px];while(q.length){const i=q.pop(),x=i%w;for(const k of[i-1,i+1,i-w,i+w,i-w-1,i-w+1]){const X=k%w,Y=k/w|0;if(k<0||k>=n||mk[k]||Math.abs(X-x)>1||X<lx||X>rx||Y<ty||Y>(F.y+F.h)*h)continue;if(Y<F.y*h&&Math.abs(X-mx)>ancho(Y))continue;if(e[k]>Math.max(4,11*Math.min(1,m.mean/70))&&!['cabinet','chair','table','sofa','bed','floor','wardrobe','desk','painting','poster'].includes(K(k))){mk[k]=1;q.push(k)}}}
      // hilos sueltos a los lados (molduras, sombras) no ensanchan el árbol
      const X=new Int32Array(w);let mx2=0;for(let i=0;i<n;i++)if(mk[i])mx2=Math.max(mx2,++X[i%w]);for(let i=0;i<n;i++)if(mk[i]&&X[i%w]<mx2*.09)mk[i]=0;F=forma(mk,w,h)}
    const mes=new Date().getMonth(),pino=G==='planta'&&F.h*h>F.w*w*1.05&&F.h>.18&&gr>-6,vale=G!=='planta'||(pino?!prot.some(q=>inside(F,q)>.5):px.length>n*.014),name={cuadro:'el cuadro',planta:pino?(mes===11||mes===0?'el árbol de Navidad':'el árbol'):'la planta',lampara:'la lámpara',chimenea:'la chimenea',escultura:'la escultura',sofa:'el sofá',cama:'la cama'}[G];
    if(!vale||G==='planta'&&!pino&&l>150&&gr<-4)continue;prot.push({mk,pino,x:F.x,y:F.y,w:F.w,h:F.h,name,kind:G,zona:true,dentro:true,forma:F,p:1,imp:clamp(.5+Math.sqrt(px.length/n)*1.1+Math.min(.25,c/250),0,1.05)});for(let i=0;i<n;i++)if(mk[i])U[i]=0}
  if(!red&&!prot.some(o=>o.pino)&&arbolEnPared(m,id,objs))return estancia(m,id,vote,objs,true);
  prot.sort((a,b)=>b.imp-a.imp);prot.splice(4);
  const H=tapaderas(m,K,prot);m.Ih=integral(H,w,h);m.H=H;const techo=new Uint8Array(n);for(let i=0;i<n;i++)if(K(i)==='ceiling'||K(i)==='floor')techo[i]=1;m.It=integral(techo,w,h);
  // hasta dónde se ve cada protagonista sin nada delante
  for(const o of prot){const x0=o.x*w|0,x1=Math.min(w,Math.ceil((o.x+o.w)*w)),yf=Math.min(h,Math.ceil((o.y+o.h)*h));o.fin=o.y+o.h;for(let y=o.y*h|0;y<Math.min(h,yf+2);y++){let c=0;for(let x=x0;x<x1;x++)c+=H[y*w+x];if(c>(x1-x0)*(['sofa','cama','cuadro'].includes(o.kind)?.25:.05)){if(y<yf+1){o.fin=(y-.5)/h;o.tapado=true}break}}o.libre=(o.fin-o.y)/o.h;
    // si la cámara ya lo corta por un lado, no vale como protagonista
    let a=0,b=0;const co=i=>Math.abs(P[i])+Math.abs(Q[i]);let cm=0,cn=0;for(let i=0;i<n;i+=2)if(o.mk[i]){cm+=co(i);cn++}cm/=cn||1;for(let y=0;y<h;y++){const i=y*w,k=i+w-1;if(o.mk[i]&&co(i)>cm*.6)a++;if(o.mk[k]&&co(k)>cm*.6)b++}if(Math.max(a,b)>o.h*h*.35){o.partido=a>b?'izquierda':'derecha';o.imp*=.4}}
  for(const k of['noche','paisaje','edificio','costa','montana','calle','flor'])delete vote[k];if(prot.length||(m.part.ceiling||0)>.05)delete vote.comida;vote.interior=(vote.interior||0)+1.3;
  if(prot.length)for(let i=objs.length;i--;)if(['interior','objeto'].includes(objs[i].kind))objs.splice(i,1);
  const name={};for(const[k,t]of[['ceiling','el techo'],['floor','el suelo'],['chair','las sillas']]){let c=0;for(let i=0;i<n;i++)if(K(i)===k)c++;if(c/n>.05)name[t]=c/n}
  const cero=new Uint8Array(n);m.skyMap=cero;m.sky=0;m.Ik=integral(cero,w,h);m.Ia=integral(cero,w,h);m.Iu=integral(U,w,h);m.U=U;m.id=id;m.cosa=k=>MOLESTA_ID(id,L,k);return{objs:prot,prot,name,line:null,interior:true}};
const zt=document.createElement('canvas');zt.width=zt.height=321;const zx=zt.getContext('2d',{willReadFrequently:true});
// una pasada del modelo de zonas; la segunda mirada va en espejo y con la exposición corregida
const pasada=(c,m,otra,z={x:0,y:0,w:1,h:1})=>{const{w,h}=m,id=new Uint8Array(w*h).fill(255);zx.imageSmoothingQuality='high';zx.save();if(otra){zx.translate(321,0);zx.scale(-1,1)}zx.drawImage(c,z.x*c.width,z.y*c.height,z.w*c.width,z.h*c.height,0,0,321,321);zx.restore();
  if(otra){const g=clamp(Math.log(112/255)/Math.log(clamp(m.mean,12,240)/255),.45,1.5),lut=new Uint8ClampedArray(256).map((_,i)=>255*(i/255)**g),D=zx.getImageData(0,0,321,321),d=D.data;for(let i=0;i<d.length;i++)if(i%4<3)d[i]=lut[d[i]];zx.putImageData(D,0,0)}
  const R=ai.seg.segment(zt),a=R.confidenceMasks[0].getAsFloat32Array();for(let y=0;y<h;y++)for(let x=0;x<w;x++){const u=((x+.5)/w-z.x)/z.w,v=((y+.5)/h-z.y)/z.h;if(u<0||v<0||u>=1||v>=1)continue;const X=u*321|0;id[y*w+x]=Math.round(a[(v*321|0)*321+(otra?320-X:X)]*255)}R.close();return id};
const zones=(c,m,vote,vistos)=>{if(!ai?.seg)return null;const{w,h,L,Q}=m,n=w*h,id=pasada(c,m),part={};
  const contar=()=>{for(const k in part)delete part[k];for(let i=0;i<n;i++){const k=ADE[id[i]]||'?';part[k]=(part[k]||0)+1/n}};contar();m.part=part;m.seg=id;
  // en una habitación un solo vistazo se deja cosas: se mira otra vez y se suma lo que falte
  if((part.sky||0)<.06&&(part.wall||0)+(part.ceiling||0)>.25)for(const z of w>h?[{x:0,y:0,w:.6,h:1},{x:.4,y:0,w:.6,h:1}]:[{x:0,y:0,w:1,h:1}]){const o=pasada(c,m,true,z);for(let i=0;i<n;i++){const a=ADE[id[i]],b=ADE[o[i]];if(!b||a===b||DELANTE.includes(a))continue;if(PROTA[b]==='planta'&&!PROTA[a])id[i]=o[i]}contar()}
  const casa_=['ceiling','floor','wall','cabinet','chair','table','sofa','bed','door','curtain','shelf','desk','armchair','bookcase','wardrobe','painting','rug'].reduce((s,k)=>s+(part[k]||0),0);
  const techo_=(part.ceiling||0)>.05&&(part.wall||0)>.08&&['chair','cabinet','painting','sofa','bed','table','floor','door','bookcase','wardrobe','curtain','tree','plant','flower','lamp','windowpane','seat','desk','shelf'].reduce((s,k)=>s+(part[k]||0),0)>.1||(part.wall||0)>.25&&(part.chair||0)+(part.painting||0)>.08;if((part.sky||0)<.06&&casa_>.5&&(techo_||(part.ceiling||0)+(part.floor||0)+(part.cabinet||0)>.12)&&(techo_||(vote.flor||0)<.15&&(vote.comida||0)<.3)&&!vistos.some(o=>['persona','animal','vehiculo','comida'].includes(o.kind)&&o.w*o.h>.1))return estancia(m,id,vote,vistos);
  // de cerca este modelo no es fiable: fuera de casa solo se usa si hay cielo abierto
  if((part.sky||0)<.1||(vote.flor||0)>.15||(vote.comida||0)>.3)return null;
  const sky=new Uint8Array(n),U=new Float32Array(n),SK=ADE.indexOf('sky'),q=[];for(let i=0;i<n;i+=3)if(id[i]===SK)q.push(Q[i]);q.sort((a,b)=>a-b);const med=q[q.length>>1],blue=med<-45,day=m.mean>80;let asoma=0;
  const sum=(...k)=>k.reduce((s,x)=>s+(part[x]||0),0),built=sum('building','house','skyscraper'),town=built>.15||sum('road','sidewalk','car','bus','van')>.25;
  const top=new Int16Array(w).fill(h);for(let x=0;x<w;x++)for(let y=h-1;y>=0;y--)if(id[y*w+x]===SK){top[x]=y;break}
  const lines=[...top].filter(y=>y<h).sort((a,b)=>a-b),line=lines[lines.length*.6|0]??h/2,name={};
  for(let i=0;i<n;i++){const k=ADE[id[i]]||'?',y=i/w|0;let u=FEO[k]??.85;
    if(k==='sky'){// sombrillas, aleros y toldos que asoman: grises y más oscuros que un cielo azul
      if(!(blue&&Q[i]>med*.5&&L[i]<150))sky[i]=1}
    else{if(town&&URBE.includes(k))u*=.3;if(day&&L[i]<46&&y>line)u=Math.max(u,.65);if(u>.3){const t=MOLESTA[k]||(L[i]<46?'la zona en sombra':u>.8?'los objetos sueltos':null);if(t)name[t]=(name[t]||0)+1/n}}
    U[i]=u}
  // lo que asoma por un borde sin llegar al suelo: sombrillas, toldos, ropa, cables...
  const As=new Uint8Array(n),vis=new Uint8Array(n);const no=i=>sky[i]||SOLO[ADE[id[i]]];for(let s=0;s<n;s++){if(no(s)||vis[s])continue;const st=[s],cc=[];vis[s]=1;let edge=0,y1=0;while(st.length){const i=st.pop(),x=i%w,y=i/w|0;cc.push(i);y1=Math.max(y1,y);if(x<1||x>w-2||y<1)edge++;for(const k of[x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])if(k>=0&&k<n&&!no(k)&&!vis[k]){vis[k]=1;st.push(k)}}
    if(edge&&y1<line&&cc.length/n<.3){asoma+=cc.length;for(const i of cc){U[i]=1;As[i]=1}}}
  asoma+=intrusos(m,id,SK,sky,U,As,line);
  if(asoma/n>.015)name['lo que asoma por el borde']=asoma/n;
  // protagonistas: árboles, torres, barcos... completos y recortados contra el cielo
  const seen=new Uint8Array(n),objs=[];for(let s=0;s<n;s++){const G=SOLO[ADE[id[s]]];if(!G||seen[s])continue;const st=[s];seen[s]=1;let A=0,x0=w,x1=0,y0=h,y1=0,ring=0,air=0;const cnt={},px=[];
    while(st.length){const i=st.pop(),x=i%w,y=i/w|0;A++;px.push(i);cnt[ADE[id[i]]]=(cnt[ADE[id[i]]]||0)+1;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);for(const[a,b]of[[x+1,y],[x-1,y],[x,y+1],[x,y-1]]){if(a<0||b<0||a>=w||b>=h)continue;const k=b*w+a,g=SOLO[ADE[id[k]]];if(g&&g[1]===G[1]){if(!seen[k]){seen[k]=1;st.push(k)}}else{ring++;air+=sky[k]}}}
    if(A/n<.012&&(x0<2||x1>w-3)&&y1<line)for(const i of px)U[i]=As[i]=1;
    const o={x:x0/w,y:y0/h,w:(x1-x0+1)/w,h:(y1-y0+1)/h},base=line/h+.02;if(o.y<base-.12&&o.y+o.h>base)o.h=base-o.y;const against=air/(ring||1);if(A/n<.012||o.w>.8||(o.w*w>o.h*h*2.2&&SOLO[Object.keys(cnt)[0]][1]==='arbol')||y0<2||against<.3)continue;
    const main=Object.entries(cnt).sort((a,b)=>b[1]-a[1])[0][0],side=x0<2||x1>w-3;const mk=new Uint8Array(n);for(const i of px)if(!As[i])mk[i]=1;objs.push({...o,name:SOLO[main][0],kind:SOLO[main][1],zona:true,forma:forma(mk,w,h),p:1,imp:clamp(.55+against*.4+Math.sqrt(A/n)*.5,0,1.1)*(side?.45:1)})}
  // escenario según lo que ocupa cada zona
  const add=(k,v)=>vote[k]=(vote[k]||0)+v;if(sum('sea','sand','water','lake')>.12)add('costa',.8);if(sum('mountain','hill')>.07)add('montana',.8);if(built>.18)add('edificio',.7);if(built>.06&&sum('road','sidewalk','car','bus','van')>.18)add('calle',.7);if(part.sky>.2&&built<.12&&sum('sidewalk','car','bus')<.1)add('paisaje',.75);
  m.skyMap=sky;m.sky=sky.reduce((a,b)=>a+b,0)/n;m.Ik=integral(sky,w,h);m.Iu=integral(U,w,h);m.Ia=integral(As,w,h);m.U=U;m.id=id;m.cosa=k=>MOLESTA_ID(id,L,k);let casa=null;if(built>.1&&built<.6){const mk=new Uint8Array(n);for(let i=0;i<n;i++)if(['building','house','skyscraper','tower'].includes(ADE[id[i]]))mk[i]=1;const F=forma(mk,w,h);if(F.w<.75&&F.y>.02)casa={x:F.x,y:F.y,w:F.w,h:F.h,name:'el edificio',kind:'edificio',forma:F,p:1,imp:.6}}return{objs,name,casa,line:line/h}};
// los dos modelos se vigilan: lo que uno ve y el otro desmiente, fuera; y si el nombre no es seguro, se dice en general
const RUEDAS=['car','van','truck','bus','minibike','bicycle','tank','trade'];
const contraste=(m,objs,vote)=>{const P=m.part;if(!P)return;const s=(...k)=>k.reduce((t,x)=>t+(P[x]||0),0);
  for(let i=objs.length;i--;){const o=objs[i];if(o.zona||!o.p)continue;
    if(o.kind==='vehiculo'){let t=0,n=0;const x1=(o.x+o.w)*m.w-1,y1=(o.y+o.h)*m.h-1;for(let y=o.y*m.h|0;y<y1;y++)for(let x=o.x*m.w|0;x<x1;x++){n++;const k=ADE[m.seg[y*m.w+x]];if(o.name==='el barco'?['boat','ship','water','sea','river'].includes(k):o.name==='el avión'?['airplane','sky'].includes(k):RUEDAS.includes(k))t++}if(n&&(t/n<(o.p<.5?.25:.1)||o.name==='el tren'&&o.p<.6))objs.splice(i,1)}
    else if(o.p<.85&&['el plátano','la manzana','la naranja'].includes(o.name))o.name='la fruta';
    else if(o.p<.72&&['el jarrón','el paraguas'].includes(o.name)){o.name='el motivo';o.kind='objeto'}
    else if(o.p<.7&&!o.seguro&&['el perro','el gato'].includes(o.name))o.name='el animal'}
  if(vote.edificio&&s('building','house','skyscraper','tower','wall','bridge','door','stairs','column')<.12)delete vote.edificio;
  if(vote.costa&&s('water','sea','sand','river','lake','swimming','waterfall','sky')<.08)delete vote.costa;
  if(vote.calle&&s('road','sidewalk','building','house','sky','streetlight',...RUEDAS)<.1)delete vote.calle;
  m.abierto=s('sky','building','skyscraper','house','tower','road','sidewalk','streetlight','bridge')};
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
    if(Math.max(dog,cat)>.15)for(const o of objs)if(o.name==='el perro'||o.name==='el gato'){o.name=dog>cat?'el perro':'el gato';o.seguro=true}
    for(const k of cats)for(const p in PLACE)if(PLACE[p].includes(k.categoryName))vote[p]=(vote[p]||0)+k.score}
  const z=zones(c,m,vote,objs);if(z){for(let i=objs.length;i--;){const o=objs[i],x=clamp((o.x+o.w/2)*m.w|0,0,m.w-1),y=clamp((o.y+o.h/2)*m.h|0,0,m.h-1);
      // detecciones dudosas en zonas feas o tapadas por un protagonista mejor
      if(o.p<.55&&(m.U[y*m.w+x]>.5||z.objs.some(q=>inside(o,q)>.5)))objs.splice(i,1)}
    objs.push(...z.objs)}
  contraste(m,objs,vote);objs.sort((a,b)=>b.imp-a.imp);return{c,m,z,objs,faces,vote,blur:blurOf(c,c.width,c.height)}};
const inter=(a,b)=>Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
const inside=(a,b)=>inter(a,b)/(a.w*a.h||1), iou=(a,b)=>{const i=inter(a,b);return i/(a.w*a.h+b.w*b.h-i)};

// ---------- Escenario y luz ----------
const place=vs=>{const v={};for(const q of vs){for(const k in q.vote)v[k]=(v[k]||0)+q.vote[k]/vs.length;
    const ps=q.objs.filter(o=>o.kind==='persona'),big=Math.max(0,...ps.map(o=>o.h*Math.sqrt(o.w))),add=(k,n)=>v[k]=(v[k]||0)+n/vs.length;
    if(big>.3||q.faces.some(f=>f.h>.12))add(ps.length>2?'grupo':'retrato',.75);
    for(const o of q.objs){const a=Math.sqrt(o.w*o.h);if(o.kind==='animal')add('animal',a*1.5);if(o.kind==='comida')add('comida',a*.9);if(o.kind==='interior')add('interior',a*.5);if(o.kind==='vehiculo')add(o.name==='el barco'?'costa':'calle',a*.7);if(o.kind==='calle')add('calle',a*.8)}
    if(q.m.sky>.22&&Math.max(0,...Object.values(q.vote))<.15)add('paisaje',.16+q.m.sky*.25);if(q.m.sky>.12)for(const k of['interior','comida'])v[k]=(v[k]||0)*.6;}
  const m=vs.reduce((a,q)=>a+q.m.mean,0)/vs.length,[k,s]=Object.entries(v).sort((a,b)=>b[1]-a[1])[0]||['detalle',0];
  const dk=vs.reduce((a,q)=>a+q.m.dark,0)/vs.length,id=s<.12?'detalle':k;const casa=vs.filter(q=>q.z?.interior).length*2>vs.length;const fuera=vs.reduce((a,q)=>a+(q.m.abierto??1),0)/vs.length>.2;return{id:fuera&&!casa&&(m<62||(m<88&&dk>.35))&&!['retrato','grupo','comida','animal','flor'].includes(id)?'noche':id,s}};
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
const LIKE={persona:'retrato',grupo:'grupo',animal:'animal',arbol:'arbol',torre:'edificio'};
const PISO=new Set(['sidewalk','road','floor','earth','path','grass','field','dirt','stairs','stairway','land','sand']);
const recipe=(v,j,site)=>{const m=v.m;if(m.seg&&!m.Iz){const k=ADE.indexOf('sky'),z=new Uint8Array(m.w*m.h);for(let i=0;i<z.length;i++)z[i]=m.seg[i]===k?1:0;m.Iz=integral(z,m.w,m.h);for(let i=0;i<z.length;i++)z[i]=PISO.has(ADE[m.seg[i]])?1:0;m.Ip=integral(z,m.w,m.h)}const b=j.b,n=b.w*b.h*m.w*m.h,q=j.main,eb=m.Ie(b)||1;
  const f={type:j.type,ar:RATIO[j.ratio],k:q?.o.kind??null,px:q?.px??.5,py:q?.py??.5,fill:q?.fill??0,hy:j.hy,sky:(m.Iz||m.Ik)(b)/n,suelo:m.Ip?m.Ip(b)/n:0,calm:m.Ic(b)/n,fg:clamp(m.Ie({...b,y:b.y+b.h*2/3,h:b.h/3})/eb,0,1),sym:mirror(m,b),symv:mirror(m,b,1),light:light(m,q&&q.o.kind!=='punto'?q.o:null).id};
  let best={fit:0,R:null};for(const s of new Set([site.id,LIKE[f.k]].filter(Boolean)))for(const R of GUIA[s]){if(!R.t.includes(f.type))continue;const p=R.r.split(' ').indexOf(j.ratio),fit=R.si(f)*(p<0?.72:1-p*.04);if(fit>best.fit)best={fit,R}}
  return best};
const judge=(v,b,ratio,site,goal,subs)=>{const m=v.m,why={},R=RULE[site.id],size=Math.max(b.w,b.h),area=b.w*b.h;
  const sAll=m.Is({x:0,y:0,w:1,h:1})||1,s=m.Is(b),dens=s/sAll/area; why.peso=clamp(Math.log2(dens)*.5+.35*(s/sAll),-.5,.75);
  // sujeto: entero, en buen sitio y con buen tamaño
  let main=null,best=-9,cut=0;
  for(const o of subs){const f=inside(o,b),person=o.kind==='persona',im=o.imp;if(f<.04)continue;
    const headIn=o.y>=b.y+b.h*.02,half=person&&headIn&&f>.5&&o.x>=b.x-.01&&o.x+o.w<=b.x+b.w+.01;
    // nunca partir una cabeza ni un animal
    if(person){const hd=o.head??{x:o.x+o.w*.2,y:o.y,w:o.w*.6,h:o.h*.2},q=inside(hd,b);if(q>.03&&q<.97)cut+=1.8*im;else if(q<=.03&&f>.15)cut+=1.7*im}
    if(o.kind==='animal'&&f<.86)cut+=1.1*im;
    if((o.solid&&f>.15&&f<.985)||(o.kind==='vehiculo'&&o.w*o.h>.05&&f>.15&&f<.93))cut+=1.3;
    if((o.kind==='animal'||person)&&f>.9&&o.y>.012&&(o.y-b.y)/b.h<.03)cut+=.5*im;
    if(o.zona){// el tronco puede quedar oculto por abajo, pero la copa y los lados tienen que caber
      const m1=.012;if(im>.5&&(o.x<b.x-m1||o.x+o.w>b.x+b.w+m1||o.y<b.y-m1))cut+=1.4*im;else if(im>.5&&(o.y-b.y)/b.h<.035)cut+=.25;if(b.y+b.h<o.y+o.h*.7)cut+=.8*im}
    else if(f<.94&&o.kind!=='punto')cut+=im*(half?.12:person?.95:.6)*(1-Math.abs(f-.5)*.6);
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
  if(m.Iu)why.feo=-(v.z?.interior?2.4:v.z?.objs[0]?.imp>.7?6:4.6)*(m.Iu(b)/(area*m.w*m.h))**.85-Math.min(1.2,12*m.Ia(b)/(area*m.w*m.h));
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
// si lo feo sigue dentro del mejor encuadre, el consejo es moverse para librarse de ello
const tapan=v=>{const c=(v.z?.prot||[]).find(o=>o.partido&&o.kind!=='planta');if(c)return`gira un poco a la ${c.partido} para que entre entero ${c.name}.`.replace(/entero (la )/,'entera $1');const t=(v.z?.prot||[]).filter(o=>o.tapado&&o.libre<.97).slice(0,2).map(o=>o.name),P=v.m.part||{};if(!t.length)return'';const q=(P.chair||0)>.02?'las sillas':(P.table||0)>.02?'la mesa':'lo que hay delante';return`acércate y dispara por encima de ${q}: así ${t.length>1?'saldrán enteros':'saldrá entero'} ${t.join(' y ')}.`.replace(/entero (la )/,'entera $1')};
const molesta=(v,j)=>{if(v.z&&v.m.Ia(j.b)/(j.b.w*j.b.h*v.m.w*v.m.h)>.006)return'da un paso adelante o a un lado para que no asome nada por el borde.';if(!v.z||v.m.Iu(j.b)/(j.b.w*j.b.h*v.m.w*v.m.h)<.09)return'';const n=Object.entries(v.z.name).filter(q=>q[1]>.02).sort((a,b)=>b[1]-a[1]).slice(0,2).map(q=>q[0]);return n.length?`avanza o sube el móvil hasta que no se vea ${n.join(' ni ')}.`:''};
const MOVE={retrato:'busca un fondo lejano y liso, y gira a la persona hacia la luz.',grupo:'sube a un escalón: desde arriba se ven todas las caras.',animal:'túmbate en el suelo; a su altura la foto cambia por completo.',costa:'baja hasta la orilla y dispara a ras de agua para captar reflejos.',montana:'busca una roca, un camino o una rama que lleve la vista al fondo.',paisaje:'busca un camino, una valla o un árbol cercano que lleve la vista al fondo.',edificio:'ponte justo en el eje de la fachada, o pégate a ella y mira hacia arriba.',calle:'colócate donde la calle se pierda a lo lejos y espera a que pase alguien.',comida:'acércate a una ventana y pon la luz a un lado del plato.',flor:'rodéala hasta tener la luz detrás: los pétalos se vuelven translúcidos.',interior:'dispara desde una puerta y úsala como marco.',noche:'busca un charco o un cristal que refleje las luces.',detalle:'prueba el mismo motivo desde arriba y desde muy abajo.'};

// ---------- Nota estética (NIMA) ----------
const SOFT=.58,nt=document.createElement('canvas');nt.width=nt.height=224;const nx=nt.getContext('2d',{willReadFrequently:true});
const beauty=(c,b)=>{nx.imageSmoothingQuality='high';nx.drawImage(c,b.x*c.width,b.y*c.height,b.w*c.width,b.h*c.height,0,0,224,224);let s=0,t=0;for(const k of ai.nima.classify(nt).classifications[0].categories){s+=k.score*(k.index+1);t+=k.score}return s/t};

// ---------- Distintas fotos de un mismo motivo ----------
const En=(v,a,b,s=6)=>v<a?clamp(1-(a-v)*s,0,1):v>b?clamp(1-(v-b)*s,0,1):1;
const clave=a=>a.tipo?a.tipo+(['media','borde','cerrado'].includes(a.tipo)?(RATIO[a.ratio]<1?' v':' h'):'')+(a.main.o.dentro||a.main.o.dos?a.main.o.name:''):a.R.n;
const vistas=(v,vi,ratios,site,subs,floja)=>{const m=v.m,A=v.c.width/v.c.height,N=m.w*m.h,out=[],line=v.z?.line??m.hz?.y??null;
  const fr=(I,b)=>I?I(b)/(b.w*b.h*N):0,gente=v.objs.filter(o=>o.kind==='persona'),bichos=v.objs.filter(o=>o.kind==='animal'&&o.p>.4);
  // nunca se parte a otra persona ni a un animal
  const prot=v.z?.prot||[],dentro=!!v.z?.interior,entero=(b,yo)=>prot.every(o=>{if(o===yo||yo?.dos?.includes(o))return true;const q=o.forma.I(b)/(o.forma.area*N);return q<(dentro?.008:.05)||q>(dentro?.985:.95)});
  const respeta=(b,yo)=>entero(b,yo)&&gente.every(o=>{if(o===yo||yo?.dos?.includes(o))return true;const hd=o.head??{x:o.x+o.w*.2,y:o.y,w:o.w*.6,h:o.h*.2},q=inside(hd,b);return q>.97||q<.03&&inside(o,b)<.12})&&v.faces.every(f=>{const q=inside(f,b);return q<.03||q>.97})&&bichos.every(o=>{const q=inside(o,b);return o===yo||q<.05||q>.93});
  // cosas partidas por el borde del cuadro: detalle fuerte en el marco que no es del protagonista
  const roce=b=>{const g=.018,t=[{...b,h:g},{...b,y:b.y+b.h-g,h:g},{...b,w:g},{...b,x:b.x+b.w-g,w:g}];let s=0;for(const q of t)s+=clamp((fr(m.Ie,q)-9)/30,0,1);return s/4};
  const push=(tipo,b,ratio,geo,o,yo)=>{if(geo<(dentro?.3:.45)||b.x<-1e-6||b.y<-1e-6||b.x+b.w>1+1e-6||b.y+b.h>1+1e-6||!respeta(b,yo))return;const ia=fr(m.Ia,b),perdona=o?.pisa?fr(o.pisa,b):0,iu=Math.max(0,fr(m.Iu,b)-perdona);if(ia>.003||iu>(dentro?.36:.09))return;if(dentro){if(fr(m.Ih,b)>(floja?.06:.002)||fr(m.It,b)>(o?.y-b.y<b.h*.14?.36:.2))return;geo*=1-roce(b)*.3;if(tipo!=='detalle'){const g=.02,l=b.x<.012?0:fr(m.Ie,{...b,w:g}),d=b.x+b.w>.988?0:fr(m.Ie,{...b,x:b.x+b.w-g,w:g});geo*=1-.6*clamp((Math.max(l,d)-12)/26,0,1)}if(tipo==='aire')geo*=clamp(1.15-iu*1.6,.2,1);if(geo<.3)return}
    const sz=Math.max(b.w,b.h),hy=line==null?null:(line-b.y)/b.h;out.push({b,ratio,vi,tipo,perdona,R:COMPONENTES[tipo],fit:geo,resta:['detalle','mediaF'].includes(tipo)?.35:tipo==='entero'?.5:o&&o===v.z?.casa&&['media','borde','asoma','copa'].includes(tipo)?.8:0,rule:.35+geo*1.45-iu*(dentro?2.4:6)+.25*sz+(ratio==='1:1'?-.04:0)-clamp(v.blur-.4,0,.3)*2,type:sz>.84?'far':sz>.52?'mid':'near',hy:hy>0&&hy<1?hy:null,main:{o,px:.5,py:.5,fill:.5}})};
  const sizes=(ratio,min,f)=>{const r=RATIO[ratio]/A;for(let h=.25;h<=1.001;h+=.05){const w=h*r;if(w>1||Math.max(w,h)<min||w<.24)continue;f(w,h)}};
  const contra=v.objs.filter(o=>o.zona&&o.forma.area>.035&&(o.kind==='arbol'||o.kind==='torre')).sort((a,b)=>b.forma.area-a.forma.area)[0]||v.z?.casa;
  if(contra&&m.sky>.2){const F=contra.forma,cw=F.w,ch=F.copa-F.y,base=Math.min(line??1,F.y+F.h);
    for(const ratio of ratios){sizes(ratio,.4,(w,h)=>{
      for(const lado of[1,-1])for(const t of[.36,.46,.56]){// a la mitad: el borde corta por el centro y el cielo llena el resto
        const x=lado>0?F.x+cw*t:F.x+cw*(1-t)-w;for(let k=0;k<13;k++){const y=F.y-h*.3+k/12*(base+.03-h*.75-(F.y-h*.3)),b={x,y,w,h};if(x<0||x+w>1||y<0||y+h>1)continue;const of=fr(F.I,b),sk=fr(m.Ik,b),fin=lado>0?(F.x+cw-x)/w:(x+w-F.x)/w,tapa=fr(F.I,{x,y,w,h:.025});
          const e={x:lado>0?x:x+w-.03,y,w:.03,h},cut=fr(F.I,e),otro=fr(F.I,{x:lado>0?x+w-.03:x,y,w:.03,h});
          let sube=0;for(let q=0;q<h;q+=.02)if(fr(F.I,{x,y:y+q,w,h:.02})>.02){sube=q/h;break}// aire real sobre las hojas
          const arriba=tapa>.02?En(tapa,.2,.62)*.9:En(sube,.04,.26),limpio=(otro<.02?1:.4)*En(cut,.42,1,2.5)*arriba;
          push('media',b,ratio,En(of,.2,.46)*En(sk,.45,.78)*En(fin,.38,.72)*limpio,contra);
          if(RATIO[ratio]>=1)push('borde',b,ratio,En(of,.07,.22,8)*En(sk,.6,.93)*En(fin,.15,.36,8)*limpio*.97,contra)}}
      for(const px of[1/3,.5,2/3,-1,-2]){const x=px===-1?F.x+cw*.5:px===-2?F.x+cw*.5-w:F.x+cw/2-w*px;
        for(const aire of[.05,.1,.16]){const y=F.y-h*aire,b={x,y,w,h},corta=(y+h-F.y)/ch;if(contra===v.z?.casa||px<0||F.toca||x>F.x-.008||x+w<F.x+cw+.008||y+h>F.y+F.h*.9)continue;push('copa',b,ratio,En(fr(F.I,b),.24,.62)*En(corta,.62,1.02,3)*En(fr(m.Ik,b),.35,.75)*(px===.5?1:.94),contra)}
        for(const d of[.45,.56,.66]){const y=F.y-h*d,b={x:px<0?x:clamp(x,0,1-w),y,w,h},of=fr(F.I,b);push('asoma',b,ratio,En(of,.09,.27,8)*En(fr(m.Ik,b),.66,.93)*En((y+h-F.y)/ch,.3,.75,3)*En(fr(m.Ic,b),.6,1,2)*.97,contra)}}});
      sizes(ratio,.3,(w,h)=>{if(Math.max(w,h)>.62)return;for(let i=0;i<5;i++)for(let k=0;k<6;k++){const b={x:F.x+(cw-w)*i/4,y:F.y+(ch-h)*k/5,w,h},of=fr(F.I,b);if(of<.78)continue;push('detalle',b,ratio,En(of,.88,1)*En(m.Ie(b)/(w*h*N),26,400,.03)*.93,contra)}})}}
  const lev=v.z&&m.id&&!dentro?new Uint8Array(N):null;if(lev)for(let i=0;i<N;i++)if(['building','house','skyscraper','tower','palm'].includes(ADE[m.id[i]]))lev[i]=1;const levantado=lev&&integral(lev,m.w,m.h);
  // el paisaje sin protagonista: colores y nubes sobre el horizonte
  if(v.z&&line!=null&&m.sky>.25&&line<.99)for(const ratio of ratios)sizes(ratio,.42,(w,h)=>{for(const hy of[.7,.8,.9])for(let i=0;i<=6;i++){const b={x:(1-w)*i/6,y:line-h*hy,w,h},of=contra?fr(contra.forma.I,b):0;if(of>.004||levantado&&fr(levantado,b)>.01||b.y<0||b.y+h>1)continue;
      const x0=Math.round(b.x*m.w),x1=Math.round((b.x+w)*m.w),y0=Math.round(b.y*m.h),y1=Math.round(line*m.h);let n=0,no=0,a=0,aa=0,q=0,qq=0;for(let y=y0;y<y1;y+=2)for(let x=x0;x<x1;x+=2){const k=y*m.w+x;if(!m.skyMap[k]){no++;continue}n++;a+=m.L[k];aa+=m.L[k]**2;q+=m.Q[k];qq+=m.Q[k]**2}if(n<20||no>(n+no)*.07)continue;
      const vida=Math.sqrt(aa/n-(a/n)**2)+Math.sqrt(qq/n-(q/n)**2);push('fondo',b,ratio,En(vida,20,999,.05)*En(fr(m.Ik,b),.55,.92)*(contra?.8:.95),{kind:'punto',name:null})}});
  // edificios: la línea del tejado cruza la foto de lado a lado, con cielo encima y fachada debajo
  const PIEDRA=['building','house','skyscraper','wall','windowpane','door','column','tower'],SUELO=['sidewalk','road','floor','earth','path','grass','field','car','fence','dirt','stairs','bench'];
  if(!dentro&&['edificio','calle','paisaje','costa','montana'].includes(site.id)&&m.seg&&m.part&&PIEDRA.reduce((s,k)=>s+(m.part[k]||0),0)>.22&&(m.part.sky||0)>.1){const W=m.w,Hh=m.h,SK=ADE.indexOf('sky'),top=new Float32Array(W).fill(-1),su=new Uint8Array(N);
    for(let i=0;i<N;i++)if(SUELO.includes(ADE[m.seg[i]]))su[i]=1;const Su=integral(su,W,Hh),cielo=new Uint8Array(N);for(let i=0;i<N;i++)cielo[i]=m.seg[i]===SK?1:0;const Sk=integral(cielo,W,Hh);
    for(let x=0;x<W;x++){let y=0;while(y<Hh&&m.seg[y*W+x]!==SK&&y<Hh*.1)y++;if(y>=Hh*.1)continue;while(y<Hh&&m.seg[y*W+x]===SK)y++;if(y<Hh&&PIEDRA.includes(ADE[m.seg[y*W+x]]))top[x]=y/Hh}
    const q={name:'el edificio',kind:'edificio'};for(const ratio of ratios)sizes(ratio,.45,(w,h)=>{for(let i=0;i<=8;i++){const x=(1-w)*i/8,a=Math.round(x*W),z=Math.min(W,Math.round((x+w)*W));let n=0,mi=1,ma=0,izq=0,der=0,ni=0,nd=0,salto=0,ult=-1;
        for(let c=a;c<z;c++){const t=top[c];if(t<0)continue;n++;mi=Math.min(mi,t);ma=Math.max(ma,t);if(ult>=0&&Math.abs(t-ult)>.05)salto++;ult=t;if(c<a+(z-a)*.25){izq+=t;ni++}if(c>z-(z-a)*.25){der+=t;nd++}}
        if(n<(z-a)*.92||!ni||!nd)continue;const sube=Math.abs(izq/ni-der/nd)/h,lin=(izq/ni+der/nd)/2;
        for(let k=0;k<7;k++){const y=lin-h*(.3+k*.06),b={x,y,w,h};if(y<0||y+h>1||mi<y+h*.08||ma>y+h*.9)continue;const su_=fr(Su,b),ci=fr(Sk,b);if(su_>.012)continue;push('tejado',b,ratio,En(ci,.34,.62)*En(sube,.16,.55)*En(su_,0,.015,8)*(salto>2?.75:1)*(.74+.25*Math.max(w,h)),q)}}})
    // cuánto tejado queda cortado por arriba pudiendo haber entrado
    const corta=b=>{let c=0,n=0;const y=Math.round(b.y*Hh);for(let x=Math.round(b.x*W);x<Math.min(W,(b.x+b.w)*W);x++){n++;if(y>1&&PIEDRA.includes(ADE[m.seg[y*W+x]])&&Sk({x:x/W,y:0,w:1.01/W,h:b.y})>1)c++}return n?c/n:0};
    const duro=new Uint8Array(N);for(let i=0;i<N;i++)if(['sidewalk','road','floor','earth','bench','path','car'].includes(ADE[m.seg[i]]))duro[i]=1;const Du=integral(duro,W,Hh),va=new Uint8Array(N);for(let i=0;i<N;i++)if(['fence','bench','chair','table','car','van','truck','railing','box'].includes(ADE[m.seg[i]]))va[i]=1;const Va=integral(va,W,Hh);
    // recorte a propósito: la esquina, el mirador o el balcón con más fuerza, ajustado y con un trozo de cielo limpio
    {const ob=new Uint8Array(N),px=new Float32Array(N),py=new Float32Array(N),nb=new Uint8Array(N);for(let i=0;i<N;i++){const k=ADE[m.seg[i]],p=PIEDRA.includes(k);nb[i]=p||k==='sky'?0:1;const e=p?Math.min(80,m.e[i]):0;ob[i]=e>24?1:0;px[i]=ob[i]*(i%W)/W;py[i]=ob[i]*(i/W|0)/Hh}const Ob=integral(ob,W,Hh),Px=integral(px,W,Hh),Py=integral(py,W,Hh),Nb=integral(nb,W,Hh);
      for(const ratio of ratios)sizes(ratio,.36,(w,h)=>{if(Math.max(w,h)>.8)return;for(let i=0;i<=12;i++)for(let k=0;k<=8;k++){const b={x:(1-w)*i/12,y:(1-h)*k/8,w,h};if(fr(Nb,b)>.012)continue;const ci=fr(Sk,b),d=fr(Ob,b),c=Ob(b);if(ci<.1||ci>.6||d<.14)continue;if(corta(b)>.06)continue;
        // el peso de las líneas, hacia el centro o un tercio, y nada importante partido justo en el borde
        const X=(Px(b)/c-b.x)/w,Y=(Py(b)/c-b.y)/h,g=.06,borde=(Ob({...b,w:w*g})+Ob({...b,x:b.x+w*(1-g),w:w*g})+Ob({...b,y:b.y+h*(1-g),h:h*g}))/(c*(3*g));push('recorte',b,ratio,En(ci,.16,.42,4)*En(X,.36,.64,4)*En(Y,.42,.68,4)*En(d,.22,.6,4)*clamp(1.35-borde*.45,.4,1)*.96,q)}})}
    // el edificio con su suelo: se ve entero, apoyado, y el corte no parte nada feo
    const ed=new Uint8Array(N),es=new Uint8Array(N);let sx=0,sy=0,sn=0;for(let i=0;i<N;i++){const k=ADE[m.seg[i]];if(PIEDRA.includes(k))ed[i]=1;if(k==='stairway'||k==='stairs'){es[i]=1;sx+=i%W/W;sy+=(i/W|0)/Hh;sn++}}const Ed=integral(ed,W,Hh),Es=integral(es,W,Hh),pisa=b=>Su(b)+Es(b),qs={...q,pisa};
    for(const ratio of ratios)sizes(ratio,.7,(w,h)=>{for(let i=0;i<=10;i++)for(let k=0;k<=4;k++){const b={x:(1-w)*i/10,y:(1-h)*k/4,w,h},e=fr(Ed,b),s=fr(Su,{...b,y:b.y+h*.8,h:h*.2});if(e<.35||s<.08||Ed(b)<Ed({x:0,y:0,w:1,h:1})*.7||fr(Du,b)>.16||fr(Va,b)>.03||corta(b)>.01)continue;push('entero',b,ratio,En(e,.45,.85,3)*En(s,.15,.9,4)*En(fr(Sk,b),.05,.5,5)*.84,qs)}});
    // una escalera lleva la vista hacia arriba
    if(sn>N*.003&&sn<N*.3){sx/=sn;sy/=sn;const qe={name:'la escalera',kind:'punto',pisa};for(const ratio of ratios)if(RATIO[ratio]<=1)sizes(ratio,.45,(w,h)=>{for(const px of[1/3,.42,.5,.58,2/3])for(const py of[.5,.6,.7]){const b={x:clamp(sx-w*px,0,1-w),y:clamp(sy-h*py,0,1-h),w,h};if(Es(b)<sn*.9||sn/(w*h*N)<.035||fr(Du,b)>.25)continue;push('escalera',b,ratio,En(sn/(w*h*N),.03,.4,20)*En((sx-b.x)/w,.33,.67,4)*En((sy-b.y)/h,.45,.75,4)*.8,qe)}})}
    // y la fachada sola: ventanas que se repiten, sin cielo ni suelo
    const pi=new Uint8Array(N);for(let i=0;i<N;i++)if(PIEDRA.includes(ADE[m.seg[i]]))pi[i]=1;const Pi=integral(pi,W,Hh);for(const ratio of ratios)sizes(ratio,.36,(w,h)=>{for(let i=0;i<=8;i++)for(let k=0;k<=8;k++){const b={x:(1-w)*i/8,y:(1-h)*k/8,w,h};if(fr(Pi,b)<.985||fr(m.Ik,b)>.02)continue;const d=fr(m.Ie,b);if(fr(m.Ic,b)>.62)continue;push('fachada',b,ratio,En(d,14,60,.05)*En(w*h,.16,.5)*clamp(1.5-Math.max(fr(m.Ie,{...b,w:.03}),fr(m.Ie,{...b,x:b.x+w-.03,w:.03}))/Math.max(d,8)*.35,.55,1)*.74,q)}})}
  // flores, platos y motivos compactos
  if(['flor','comida','detalle'].includes(site.id)){const o=subs.filter(o=>(o.solid||o.kind==='comida')&&o.w*o.h>.05).sort((a,b)=>b.w*b.h*b.imp-a.w*a.h*a.imp)[0];if(o){const q={...o,name:o.name??(site.id==='flor'?'la flor':'el motivo')};
    for(const ratio of ratios)sizes(ratio,.4,(w,h)=>{for(const lado of[1,-1])for(const t of[.42,.5]){const x=lado>0?o.x+o.w*t:o.x+o.w*(1-t)-w,y=clamp(o.y+o.h/2-h/2,0,1-h),b={x,y,w,h},alto=o.h/h,ancho=o.w*(1-t)/w;push('mediaF',b,ratio,En(alto,.62,.95)*En(ancho,.3,.62)*.93,q)}
      if(Math.max(w,h)<.62&&w<o.w*.8&&h<o.h*.8)push('detalle',{x:o.x+(o.w-w)/2,y:o.y+(o.h-h)/2,w,h},ratio,.9,q)})}}
  // cualquier motivo reconocido: ajustado, con aire alrededor y, si es un vehículo, solo la mitad
  const uno=v.objs.filter(o=>!o.zona&&o.name&&o.kind!=='punto'&&o.imp>.3&&o.w*o.h>.03)[0],fuera=dentro?[]:[...new Set([v.z?.casa,contra])].filter(o=>o&&!o.forma.toca&&o.w<.8),lista=dentro?[]:fuera.length?fuera:uno&&site.id!=='grupo'&&!(gente.length>1&&uno.kind==='persona')?[uno]:[];
  const solo=(b,o)=>dentro?prot.every(q=>q===o||inside(q,b)<.12):o.forma||v.objs.every(q=>q===o||q.kind==='punto'||q.imp<.3||inside(q,b)<.12||inside(o,q)>.6);
  for(const o of lista)for(const ratio of ratios)sizes(ratio,dentro?.27:.4,(w,h)=>{const f=Math.max(o.w/w,o.h/h);if(f<=1)for(const px of[1/3,.5,2/3])for(const py of[.42,.5,.58]){const b={x:clamp(o.x+o.w/2-w*px,0,1-w),y:clamp(o.y+o.h/2-h*py,0,1-h),w,h};if(inside(o,b)<.985||!solo(b,o))continue;
        const mx=Math.min(o.x-b.x,b.x+w-o.x-o.w)/w,my=Math.min(o.y-b.y,(o.forma?1:b.y+h-o.y-o.h))/h,ok=Math.min(1,.5+Math.min(mx,my)*12);
        if(px===.5)push('cerrado',b,ratio,En(f,o.forma?.72:.8,.94)*ok*(o.forma?.97:.86),o,o);else push('aire',b,ratio,En(f,.34,.62)*ok*.88*En(fr(m.Ic,b),.35,1,2),o,o)}
      if(o.kind==='vehiculo'||o.kind==='planta')for(const lado of[1,-1]){const x=lado>0?o.x+o.w*.48:o.x+o.w*.52-w,b={x,y:clamp(o.y+o.h/2-h/2,0,1-h),w,h};push('mediaF',b,ratio,En(o.h/h,.66,.95)*En(o.w*.52/w,.42,.9)*.85,o,o)}
      if(dentro&&o.kind==='planta'&&Math.max(w,h)<.5)for(let k=0;k<5;k++){const b={x:o.x+o.w/2-w/2,y:o.y+(o.h-h)*k/4,w,h};if(b.y<o.y)continue;push('detalle',b,ratio,En(fr(o.forma.I,b),.66,1)*.95,o,o)}});
  // dentro de casa: cada protagonista limpio; si algo lo tapa por abajo, se corta justo antes
  // última fila libre en el ancho de un encuadre, buscando desde lo alto del protagonista
  const libreEn=(x,w,y0)=>{const a=Math.max(0,Math.floor(x*m.w)),z=Math.min(m.w,Math.ceil((x+w)*m.w));for(let y=Math.max(0,y0*m.h|0);y<m.h;y++)for(let i=a;i<z;i++)if(m.H[y*m.w+i])return y/m.h;return 1};
  const tam=(ratio,f)=>{const r=RATIO[ratio]/A;for(let h=.15;h<=1.001;h+=.02){const w=h*r;if(w<=1&&w>=.2)f(w,h)}};
  const blando=o=>['planta','lampara','escultura'].includes(o.kind);
  if(dentro)for(const o of prot.slice(0,3)){if(o.libre<(blando(o)?.5:.9))continue;if(o.partido)continue;const vh=o.fin-o.y,bordes=prot.filter(q=>q!==o).flatMap(q=>[q.x+q.w+.012,q.x-.012]);
    for(const ratio of ratios)tam(ratio,(w,h)=>{if(w<o.w||Math.max(w,h)<=.26)return;const cx=o.x+o.w/2,X=[1/3,.42,.5,.58,2/3].map(p=>cx-w*p);for(const q of bordes)X.push(q,q-w);
      for(const x of X){if(x<0||x+w>1||x>o.x+.004||x+w<o.x+o.w-.004)continue;const tope=libreEn(x,w,o.y),fin=Math.min(o.fin,tope),v=(fin-o.y)/o.h,corta=v<(blando(o)?.97:.9);if(corta&&(!blando(o)||v<.55))continue;const vis=fin-o.y,f=Math.max(o.w/w,vis/h);if(f>1)continue;const px=(cx-x)/w,centro=Math.abs(px-.5)<.09;
        for(const y of corta?[fin-h]:[.4,.5,.6].map(p=>o.y+vis/2-h*p).concat(tope-h,fin+.012-h)){const b={x,y,w,h},lado=Math.min(o.x-x,x+w-o.x-o.w)/w,arr=(o.y-y)/h,ab=(y+h-fin)/h;if(arr<.012||arr>.3||!corta&&ab<-.004)continue;const ok=Math.min(1,.6+Math.min(lado,arr,corta?1:Math.max(ab,.025))*13);
          if(centro)push(corta?'alto':'cerrado',b,ratio,En(f,.7,.95)*En(o.w/w,.45,1,2)*ok*.97*(corta?.75+.25*v:1),o,o);else if(f<.8)push('aire',b,ratio,En(f,.38,.72)*ok*.9*En(fr(m.Ic,b),.3,1,2)*(corta?.75+.25*v:1)*En(px<.5?px:1-px,.24,.4),o,o)}}
      if(o.kind==='planta'&&w<o.w*1.05&&h<vh*.75)for(let k=0;k<5;k++)push('detalle',{x:o.x+o.w/2-w/2,y:o.fin-.02-h-(vh*.6)*k/4,w,h},ratio,En(fr(o.forma.I,{x:o.x+o.w/2-w/2,y:o.fin-.02-h-(vh*.6)*k/4,w,h}),.72,1)*.95,o,o)})}
  // y dos protagonistas juntos
  if(dentro)for(let i=0;i<prot.length;i++)for(let k=i+1;k<prot.length;k++){const a=prot[i],c=prot[k];if(Math.min(a.imp,c.imp)<.55||[a,c].some(o=>o.partido||o.libre<(blando(o)?.5:.9)))continue;const x=Math.min(a.x,c.x),y=Math.min(a.y,c.y),W=Math.max(a.x+a.w,c.x+c.w)-x,[p,q]=a.x+a.w/2<c.x+c.w/2?[a,c]:[c,a];
    const min=Math.max(...[a,c].map(o=>blando(o)?o.y+o.h*.55:Math.min(o.fin,o.y+o.h))),max=Math.max(a.fin,c.fin)+.03;
    for(const ratio of ratios)tam(ratio,(w,h)=>{if(w<W)return;for(const px of[0,.25,.5,.75,1]){const bx=clamp(x-(w-W)*px,0,1-w),tope=Math.min(max,libreEn(bx,w,y));if(tope<min-.004)continue;for(const fin of[tope,(tope+min)/2,min]){const b={x:bx,y:fin-h,w,h},arr=(y-b.y)/h;if(bx>x+.004||bx+w<x+W-.004||arr<.012||arr>.25)continue;const mx=Math.min(x-bx,bx+w-x-W)/w,ver=Math.min(...[a,c].map(o=>clamp((fin-o.y)/o.h,0,1))),o={x,y,w:W,h:fin-y,name:p.name+' y '+q.name,kind:'pareja',dos:[a,c]};push('pareja',b,ratio,En(W/w,.74,.97)*Math.min(1,.6+Math.min(mx+.01,arr)*12)*(.7+.3*ver),o,o)}}})}
  for(let i=0;i<gente.length;i++)for(let k=i+1;k<gente.length;k++){const a=gente[i],c=gente[k],x=Math.min(a.x,c.x),y=Math.min(a.y,c.y),W=Math.max(a.x+a.w,c.x+c.w)-x,H=Math.max(a.y+a.h,c.y+c.h)-y;if(gente.length<3||W>a.w+c.w+.05||Math.min(a.h,c.h)<Math.max(a.h,c.h)*.7||H<.15)continue;const o={x,y,w:W,h:H,name:'las dos personas',kind:'grupo',dos:[a,c]};
    for(const ratio of ratios)sizes(ratio,.36,(w,h)=>{const f=Math.max(W/w,H/h);if(f>1)return;const b={x:clamp(x+W/2-w/2,0,1-w),y:clamp(y+H*.5-h*.5,0,1-h),w,h};if(inside(o,b)<.985)return;push('personas',b,ratio,En(f,.76,.93)*Math.min(1,.6+Math.min(y-b.y,b.x+w-x-W,x-b.x)*14),o,o)})}
  // personas: planos clásicos, cortando solo donde se debe
  for(const o of gente.filter(o=>o.head&&o.head.h>.07).sort((a,b)=>b.head.h-a.head.h).slice(0,2)){const H=o.head,cx=H.x+H.w/2;for(const[tipo,k,rs]of[['primer',2.5,['4:5','1:1','3:4']],['medio',4.3,['4:5','3:4','3:2']]])for(const ratio of ratios){if(!rs.includes(ratio))continue;const r=RATIO[ratio]/A;for(const z of[.9,1,1.12]){const h=H.h*k*z,w=h*r;if(h>1||w>1||Math.max(w,h)<.34||w<H.w*1.5||o.y+o.h<H.y+h*.8)continue;for(const px of[.5,.4,.6]){const b={x:clamp(cx-w*px,0,1-w),y:clamp(H.y-h*.09,0,1-h),w,h};if(H.y<b.y+.004)continue;push(tipo,b,ratio,(px===.5?.95:.9)*En(Math.abs((cx-b.x)/w-px),0,.05),o,o)}}}}
  // de cada tipo, las mejores y distintas entre sí
  const sel=[];for(const t of new Set(out.map(clave))){const l=out.filter(a=>clave(a)===t).sort((a,b)=>b.rule-a.rule),k=[];for(const a of l){if(k.length>=4)break;if(k.some(q=>iou(q.b,a.b)>.72))continue;k.push(a)}sel.push(...k)}
  return sel};
// ---------- Fotos a través de una ventana ----------
// marco, persiana o canto de la puerta: una masa oscura y lisa pegada al borde, de cantos rectos, con la escena mucho más clara detrás
const ensancha=(A,w,h,r)=>{const o=A.slice();for(let i=0;i<A.length;i++)if(A[i]){const x=i%w,y=i/w|0;for(let v=-r;v<=r;v++)for(let u=-r;u<=r;u++)if(x+u>=0&&x+u<w&&y+v>=0&&y+v<h)o[(y+v)*w+x+u]=1}return o};
const vale=R=>R&&R.w>=.3&&R.h>=.25&&R.w*R.h>=.12;
// el mayor rectángulo que no toca lo marcado
const limpio=(M,w,h)=>{const G=ensancha(M,w,h,3),alto=new Int32Array(w);let R=null,A=0;for(let y=0;y<h;y++){for(let x=0;x<w;x++)alto[x]=G[y*w+x]?0:alto[x]+1;const st=[];for(let x=0;x<=w;x++){const v=x<w?alto[x]:0;let s=x;while(st.length&&st.at(-1)[1]>=v){const[a,t]=st.pop();s=a;const W=x-a,val=W*t*(Math.min(W,t)>Math.min(w,h)*.3?1:.3);if(val>A){A=val;R={x:a/w,y:(y-t+1)/h,w:W/w,h:t/h}}}st.push([s,v])}}return R};
// cantos rectos, lado a lado: por fuera una franja oscura y lisa hasta el borde de la foto, por dentro la escena
const cantos=(m,solo,sinAbajo,seguro)=>{const{w,h,L,e}=m,n=w*h,ord=Float32Array.from(L).sort(),p75=ord[n*.75|0],md=a=>a.sort((x,y)=>x-y)[a.length>>1]??0;if(p75<45)return null;const M=new Uint8Array(n);let lados=0;
  for(const lado of solo?['ab']:sinAbajo?['iz','de','ar']:['iz','de','ar','ab']){const H=lado==='iz'||lado==='de',K=H?h:w,F=H?w:h,at=(k,d)=>lado==='iz'?k*w+d:lado==='de'?k*w+w-1-d:lado==='ar'?d*w+k:(h-1-d)*w+k;let B=null;
    for(const f of[.85,.7,.55,.4,.27,.17]){const T=Math.min(p75*f,80),C=new Uint16Array(K*(F+1));for(let k=0;k<K;k++)for(let d=0;d<F;d++)C[k*(F+1)+d+1]=C[k*(F+1)+d]+(L[at(k,d)]<T?1:0);
      const mide=(a,b)=>{let app=0,sal=0,amb=0,cel=0,osc=0,g=0;for(let k=1;k<K-1;k++){const d=Math.round(a+(b-a)*k/(K-1));if(d<3)continue;if(d>F-5)return null;app++;cel+=d-1;osc+=C[k*(F+1)+d-1];const o=(L[at(k,d-2)]+L[at(k,d-3)])/2,i=(L[at(k,d+2)]+L[at(k,d+3)])/2;if(o<T&&i-o>Math.max(13,i*.3)){sal++;g+=Math.min(60,L[at(k,d+1)]-L[at(k,d-2)])}else if(o<T&&i<T)amb++}
        if(app<K*.4||cel<n*.018||sal<app*.42||sal<K*.25||sal+amb<app*.86||osc<cel*.9)return null;return{a,b,T,v:g+sal*4,cel}};
      const top=F*.52,lo=-F*.12;for(let a=lo;a<=top;a+=2)for(let b=lo;b<=top;b+=2){if(Math.abs(a-b)>F*.42)continue;const q=mide(a,b);if(q&&(!B||q.v>B.v))B=q}}
    if(!B)continue;const px=[];for(let k=0;k<K;k++){const d=Math.round(B.a+(B.b-B.a)*k/(K-1));for(let z=0;z<d;z++)px.push(at(k,z))}
    if(md(px.map(i=>e[i]))>(solo||seguro?9:6))continue;
    // un suelo o un mar oscuros bajo el horizonte no son un marco
    if(lado==='ab'&&!solo&&m.seg&&px.filter(i=>TIERRA.has(ADE[m.seg[i]])).length>px.length*.5)continue;
    // el césped o la tierra en sombra tienen color; el marco no
    if(lado==='ab'){const P=px.map(i=>m.P[i]),Q=px.map(i=>m.Q[i]),l=md(px.map(i=>L[i]));if(Math.abs(md(P))+Math.abs(md(Q))>Math.max(7,l*.28))continue}
    if(solo){let c=0,t=0;for(let k=0;k<K;k++){const d=Math.round(B.a+(B.b-B.a)*k/(K-1));for(let z=3;z<12;z++)if(d+z>=0&&d+z<F){const i=at(k,d+z);t++;if(m.seg?CIELO.has(ADE[m.seg[i]]):m.skyMap[i])c++}}
      if(c>t*.3)continue}
    for(const i of px)M[i]=1;lados++}
  if(!lados)return null;if(solo)return{M};const R=limpio(M,w,h);return vale(R)?{...R,M}:null};
export const marco=m=>{const{w,h,L,e}=m,n=w*h,ord=Float32Array.from(L).sort(),p75=ord[n*.75|0],md=a=>a.sort((x,y)=>x-y)[a.length>>1]??0;if(p75<70)return null;
  const crece=(A,r)=>ensancha(A,w,h,r);
  const trozos=A=>{const B=new Uint8Array(n),out=[];for(let s=0;s<n;s++){if(!A[s]||B[s])continue;const st=[s],px=[];B[s]=1;let ar=0,ab=0,iz=0,de=0;while(st.length){const i=st.pop(),x=i%w,y=i/w|0;px.push(i);if(!y)ar++;if(y===h-1)ab++;if(!x)iz++;if(x===w-1)de++;for(const k of[x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])if(k>=0&&k<n&&A[k]&&!B[k]){B[k]=1;st.push(k)}}out.push({px,ar,ab,iz,de})}return out.sort((a,b)=>b.px.length-a.px.length)};
  for(const f of[.62,.52,.43,.35,.28,.21,.15]){const T=Math.min(p75*f,105);let D=new Uint8Array(n);for(let i=0;i<n;i++)D[i]=L[i]<T?1:0;
    // se cierran los brillos finos del perfil
    const no=a=>a.map(v=>v?0:1);D=no(crece(no(crece(D,2)),2));
    const M=new Uint8Array(n);let hay=false;const T0=trozos(D).filter(t=>t.px.length>n*.015);for(const t of T0)if(t.ar>w*.4||t.iz>h*.45||t.de>h*.45)hay=true;if(!hay)continue;for(const t of T0)if(t.ar>w*.4||t.iz>h*.45||t.de>h*.45||t.ab>w*.6)for(const i of t.px)M[i]=1;
    const huecos=trozos(no(M)),O=huecos[0];if(!O||O.px.length<n*.15)continue;for(const t of huecos.slice(1))if(t.px.length<n*.1)for(const i of t.px)M[i]=1;
    const dentro=[],masa=[];let N=0;for(const i of O.px)dentro.push(L[i]);for(let i=0;i<n;i++)if(M[i]){N++;masa.push(i)}const lo=md(dentro),lm=md(masa.map(i=>L[i]));
    if(N<n*.03||lo<70||lo<lm*2+22||md(masa.map(i=>e[i]))>9)continue;
    // ventanas, tejas u hojas dentro de la masa: es parte del paisaje, no un marco
    const V0=crece(no(M),2);let liso=0,rug=0;for(const i of masa)if(!V0[i]){liso++;if(e[i]>22)rug++}if(rug>liso*.2)continue;
    // el canto: salto fuerte de luz y casi todo en unas pocas rectas
    const canto=[];let salto=0;const V=new Uint8Array(n);for(const i of O.px)V[i]=1;for(const i of O.px){const x=i%w,y=i/w|0;for(const[u,v]of[[-1,0],[1,0],[0,-1],[0,1]]){const X=x+u,Y=y+v;if(X<0||Y<0||X>=w||Y>=h||V[Y*w+X])continue;canto.push([x,y]);const a=clamp(y-v*3,0,h-1)*w+clamp(x-u*3,0,w-1),b=clamp(y+v*3,0,h-1)*w+clamp(x+u*3,0,w-1);if(L[a]-L[b]>Math.max(28,lo*.22))salto++;break}}
    if(canto.length<Math.min(w,h)*.5||salto<canto.length*.6)continue;let resto=canto,cubre=0;for(let q=0;q<4&&resto.length>canto.length*.08;q++){let best=0,bt=0,bd=0;for(let t=0;t<60;t++){const c=Math.cos(t*Math.PI/60),s=Math.sin(t*Math.PI/60),H={};for(const[x,y]of resto){const d=Math.round((x*c+y*s)/2);H[d]=(H[d]||0)+1}for(const d in H){const k=H[d]+Math.max(H[+d-1]||0,H[+d+1]||0);if(k>best){best=k;bt=t;bd=+d}}}
      if(best<Math.min(w,h)*.1)break;const c=Math.cos(bt*Math.PI/60),s=Math.sin(bt*Math.PI/60);resto=resto.filter(([x,y])=>Math.abs(x*c+y*s-bd*2)>3.2);cubre=canto.length-resto.length}
    if(cubre<canto.length*.72)continue;
    const R=limpio(M,w,h);if(!vale(R))continue;return{...R,M}}
  return null};
const TIERRA=new Set(['sea','water','river','lake','sand','earth','grass','field','mountain','hill','land','road','path','dirt','tree','rock']);
const CIELO=new Set(['sky','sea','water','river','lake','mountain','hill']);
const FUERA=['sky','building','house','skyscraper','tower','tree','palm','grass','plant','mountain','hill','sea','water','river','lake','sand','road','sidewalk','earth','path','field','car','bridge','fence','rock','streetlight'];
// Márgenes añadidos a una foto (bandas lisas blancas, negras o de color): devuelve la parte con imagen, o null si no hay
export const margen=c=>{const W=c.width,H=c.height,d=c.getContext('2d').getImageData(0,0,W,H).data;let x0=0,y0=0,x1=W,y1=H;
  const dif=(x,y,r)=>{const i=(y*W+x)*4;return Math.max(Math.abs(d[i]-r[0]),Math.abs(d[i+1]-r[1]),Math.abs(d[i+2]-r[2]))};
  let seguro=false;for(let vuelta=0;vuelta<6;vuelta++){const halla=[];for(const lado of['iz','de','ar','ab']){const v=lado==='iz'||lado==='de',L=v?y1-y0:x1-x0,F=v?x1-x0:y1-y0,pt=(k,z)=>lado==='iz'?[x0+z,y0+k]:lado==='de'?[x1-1-z,y0+k]:lado==='ar'?[x0+k,y0+z]:[x0+k,y1-1-z];
      // las esquinas pueden venir redondeadas: se mira el tramo central
      const a=Math.round(L*.06),b=L-a,paso=Math.max(1,L/400|0),z0=Math.min(3,F>>5),C=[[],[],[]];for(let k=a;k<b;k+=paso){const[x,y]=pt(k,z0),i=(y*W+x)*4;for(let q=0;q<3;q++)C[q].push(d[i+q])}
      const r=C.map(s=>s.sort((m,n)=>m-n)[s.length>>1]),otra=(z,t)=>{let n=0,m=0;for(let k=a;k<b;k+=paso){const[x,y]=pt(k,z);n++;if(dif(x,y,r)>t)m++}return m/n};
      let z=z0;if(otra(z,8)>.02)continue;while(z<F*.45&&otra(z,8)<=.03)z++;if(z>=F*.45||z<Math.max(3,F*.004))continue;
      // tiene que acabar de golpe, en línea recta: un cielo o una pared lisos no acaban así
      halla.push({lado,z:z+Math.max(3,F*.004|0),pt,r,a,b,paso,z0:z,fin:Math.min(F-1,z+Math.max(14,F*.02|0)),inset:Math.max(3,F*.004|0)})}
    // al medir el corte no cuentan los trozos que tapa otro margen
    const tapa=(x,y,l)=>halla.some(m=>m.lado!==l&&(m.lado==='iz'?x<x0+m.z:m.lado==='de'?x>=x1-m.z:m.lado==='ar'?y<y0+m.z:y>=y1-m.z));
    // la compresión ensucia unos píxeles antes del borde: se busca dónde cambia de verdad
    const pide=seguro||halla.length>1?.45:.8;for(const m of halla){m.corte=0;for(let z=m.z0;z<=m.fin;z++){let n=0,t=0;for(let k=m.a;k<m.b;k+=m.paso){const[x,y]=m.pt(k,z);if(tapa(x,y,m.lado))continue;t++;if(dif(x,y,m.r)>14)n++}if(t&&n/t>pide){m.corte=n/t;m.z=z+m.inset;break}}}
    const ok=halla.filter(m=>m.corte);if(!ok.length)break;seguro=true;let X0=x0,Y0=y0,X1=x1,Y1=y1;for(const m of ok){if(m.lado==='iz')X0+=m.z;if(m.lado==='de')X1-=m.z;if(m.lado==='ar')Y0+=m.z;if(m.lado==='ab')Y1-=m.z}
    if(X1-X0<W*.25||Y1-Y0<H*.2)break;x0=X0;y0=Y0;x1=X1;y1=Y1}
  return x0||y0||x1<W||y1<H?{x:x0/W,y:y0/H,w:(x1-x0)/W,h:(y1-y0)/H}:null};
const PEGATE='pega el móvil al cristal o abre la ventana, y sube del todo la persiana si la hay: sin marco de por medio tendrás mucho más sitio para encuadrar.';
const TIERRA_DE=m=>{let n=0,t=0;for(let y=Math.floor(m.h*.93);y<m.h;y++)for(let x=0;x<m.w;x++){t++;if(['grass','field','tree','plant','sand','earth'].includes(ADE[m.seg[y*m.w+x]]))n++}return n>t*.6};
const prohibe=(v,M)=>{const m=v.m;if(!m.Ia)return;const a=m.Ia,u=m.Iu,I=integral(ensancha(M,m.w,m.h,1),m.w,m.h);m.Ia=b=>a(b)+I(b);m.Iu=b=>Math.min(u(b)+I(b),b.w*b.h*m.w*m.h)};
// cables: líneas finas, largas y oscuras con cielo a los dos lados. En el mapa pequeño no se ven, así que se miran más grandes
export const cables=v=>{const m=v.m,c=v.c;if(!m.seg||(m.part?.sky||0)<.04)return null;const K=Math.min(1,760/Math.max(c.width,c.height)),W=Math.round(c.width*K),H=Math.round(c.height*K),t=document.createElement('canvas');t.width=W;t.height=H;const x=t.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';x.drawImage(c,0,0,W,H);
  const d=x.getImageData(0,0,W,H).data,n=W*H,L=new Float32Array(n);for(let i=0;i<n;i++)L[i]=.3*d[i*4]+.59*d[i*4+1]+.11*d[i*4+2];
  const sk=ADE.indexOf('sky'),no=new Uint8Array(m.w*m.h);for(let i=0;i<no.length;i++)no[i]=m.seg[i]===sk?0:1;const E=ensancha(no,m.w,m.h,1),cel=(a,b)=>!E[Math.min(m.h-1,b*m.h/H|0)*m.w+Math.min(m.w-1,a*m.w/W|0)];
  const on=new Uint8Array(n),G=[[1,0],[0,1],[1,1],[1,-1]];for(let b=4;b<H-4;b++)for(let a=4;a<W-4;a++){if(!cel(a,b))continue;const i=b*W+a;let z=0;for(const[u,w]of G){const k=u&&w?3:4;z=Math.max(z,Math.min(L[i+(w*W+u)*k],L[i-(w*W+u)*k])-L[i])}if(z>7)on[i]=1}
  // trozos de línea
  const S=new Uint8Array(n),seg=[];for(let s=0;s<n;s++){if(!on[s]||S[s])continue;const st=[s],px=[];S[s]=1;while(st.length){const i=st.pop();px.push(i);const a=i%W,b=i/W|0;for(let w=-2;w<3;w++)for(let u=-2;u<3;u++){const k=(b+w)*W+a+u;if(a+u>=0&&a+u<W&&b+w>=0&&b+w<H&&on[k]&&!S[k]){S[k]=1;st.push(k)}}}
    if(px.length<12)continue;let mx=0,my=0;for(const i of px){mx+=i%W;my+=i/W|0}mx/=px.length;my/=px.length;let xx=0,yy=0,xy=0;for(const i of px){const a=i%W-mx,b=(i/W|0)-my;xx+=a*a;yy+=b*b;xy+=a*b}const g=.5*Math.atan2(2*xy,xx-yy),C=Math.cos(g),Z=Math.sin(g);let lo=1e9,hi=-1e9,an=0;for(const i of px){const a=i%W-mx,b=(i/W|0)-my,p=a*C+b*Z;lo=Math.min(lo,p);hi=Math.max(hi,p);an+=(b*C-a*Z)**2}const len=hi-lo;an=Math.sqrt(an/px.length);if(len>14&&an<1.3+len*.02&&px.length>len*.6&&px.length<len*4.5)seg.push({mx,my,C,Z,lo,hi,len})}
  // un cable puede verse a tramos: se suman los que van en la misma línea
  const M=new Uint8Array(m.w*m.h),usa=new Set();let hay=0;for(const s of seg.sort((a,b)=>b.len-a.len)){if(usa.has(s))continue;let lo=s.lo,hi=s.hi,sum=s.len;const g=[s];for(const o of seg){if(o===s||usa.has(o))continue;const a=o.mx-s.mx,b=o.my-s.my,p=a*s.C+b*s.Z,q=Math.abs(b*s.C-a*s.Z);if(q<3+Math.abs(p)*.04&&Math.abs(s.C*o.C+s.Z*o.Z)>.985){g.push(o);sum+=o.len;lo=Math.min(lo,p-o.len/2);hi=Math.max(hi,p+o.len/2)}}
    if(sum<Math.max(W,H)*.075||sum<(hi-lo)*.35)continue;
    // un cable es fino, seguido y con cielo liso a los lados; una nube o el canto de un objeto, no
    let si=0,tot=0,lis=0;for(const o of g)for(let p=o.lo;p<=o.hi;p++){const a=o.mx+p*o.C,b=o.my+p*o.Z,at=q=>{const u=Math.round(a-q*o.Z),w=Math.round(b+q*o.C);return u<0||w<0||u>=W||w>=H?-1:w*W+u};tot++;const A=at(6),B=at(-6),A2=at(10),B2=at(-10);if(A<0||B<0||A2<0||B2<0)continue;let mi=255;for(let q=-2;q<3;q++){const i=at(q);if(i>=0)mi=Math.min(mi,L[i])}const z=Math.min(L[A],L[B])-mi;if(z>9)si++;if(Math.abs(L[A]-L[B])<Math.max(7,z*.5)&&Math.abs(L[A]-L[A2])<7&&Math.abs(L[B]-L[B2])<7&&cel(A%W,A/W|0)&&cel(B%W,B/W|0))lis++}
    if(si<tot*.6||lis<tot*.6)continue;g.forEach(o=>usa.add(o));hay++;const pinta=p=>{const a=s.mx+p*s.C,b=s.my+p*s.Z;if(a<0||b<0||a>=W||b>=H||m.seg[Math.min(m.h-1,b*m.h/H|0)*m.w+Math.min(m.w-1,a*m.w/W|0)]!==sk)return false;M[Math.min(m.h-1,b*m.h/H|0)*m.w+Math.min(m.w-1,a*m.w/W|0)]=1;return true};
    for(let p=lo;p<=hi;p++)pinta(p);for(let p=lo;p>lo-W*.3&&pinta(p);p--);for(let p=hi;p<hi+W*.3&&pinta(p);p++);}
  return hay?{M,hay}:null};
// si hay ventana de por medio, la foto es solo lo que se ve por el hueco
const mira=c=>{const v=hueco(c),T=v.z&&!v.z.interior&&cables(v);if(T){prohibe(v,T.M);v.cable=true}return v};
const hueco=c=>{const v=look(c);if(v.vote.flor>.15||v.vote.comida>.3)return v;let H={x:0,y:0,w:1,h:1},m=v.m,k=c,hay=false;
  // se prueba cada forma de ver el marco y se queda la que deja más foto; lo que falte sale en la vuelta siguiente
  for(let t=0;t<5;t++){let g=null;for(const R of[marco(m),cantos(m,false,false,hay),cantos(m,false,true,hay)].filter(R=>R&&H.w*R.w>=.3&&H.h*R.h>=.25).sort((a,b)=>b.w*b.h-a.w*a.h)){const G={x:H.x+R.x*H.w,y:H.y+R.y*H.h,w:R.w*H.w,h:R.h*H.h};
      // una persona o un animal oscuros no son un marco
      if(v.objs.some(o=>{if(!['persona','animal'].includes(o.kind)||(o.p??((v.m.part?.person||0)>.08?1:0))<=.5)return false;if(o.w*o.h>.12&&inside(o,G)<(o.kind==='persona'?.85:.72)&&(G.x>.04)+(G.y>.04)+(G.x+G.w<.96)+(G.y+G.h<.96)<2)return true;let n=0,t=0;for(let y=0;y<m.h;y++)for(let x=0;x<m.w;x++){const X=H.x+(x+.5)/m.w*H.w,Y=H.y+(y+.5)/m.h*H.h;if(X>o.x&&X<o.x+o.w&&Y>o.y&&Y<o.y+o.h){t++;n+=R.M[y*m.w+x]}}return n>t*.3}))continue;g=G;break}
    if(!g)break;
    H=g;hay=true;k=document.createElement('canvas');k.width=Math.round(c.width*H.w);k.height=Math.round(c.height*H.h);k.getContext('2d').drawImage(c,H.x*c.width,H.y*c.height,H.w*c.width,H.h*c.height,0,0,k.width,k.height);m=maps(k)}
  if(!hay){// una franja negra solo por abajo puede ser el marco o un murete en sombra: no entra en ninguna foto
    const verde=v.m.seg&&TIERRA_DE(v.m),B=!v.z?.interior&&!(v.z&&verde)&&cantos(v.m,true),L=B&&!v.z?limpio(B.M,m.w,m.h):null;if(B)prohibe(v,B.M);
    if(!vale(L))return v;H=L;k=document.createElement('canvas');k.width=Math.round(c.width*H.w);k.height=Math.round(c.height*H.h);k.getContext('2d').drawImage(c,H.x*c.width,H.y*c.height,H.w*c.width,H.h*c.height,0,0,k.width,k.height)}
  const q=look(k),P=q.m.part||{};
  // dentro de casa y con algo bonito a la vista (cuadro, árbol, lámpara) se fotografía eso, no el hueco
  if(v.z?.interior&&v.z.prot?.length)return v;if(FUERA.reduce((s,x)=>s+(P[x]||0),0)<.3&&!(q.m.mean>55&&(H.x>.04)+(H.y>.04)+(H.x+H.w<.96)+(H.y+H.h<.96)>2)&&(q.z?.interior||q.m.mean<(q.objs.some(o=>['persona','animal'].includes(o.kind)&&o.p>.5)?45:85)))return v;q.hueco=H;const B=cantos(q.m,true);if(B)prohibe(q,B.M);return q};
// ---------- Búsqueda ----------
export const analyse=async(views,goal)=>{const vs=[];for(const c of views){vs.push(mira(c));await new Promise(r=>setTimeout(r))}
  const site=place(vs);if(goal==='Comida'&&site.id==='detalle')site.id='comida';const all=[];
  const ratios=goal==='Para historias'?['9:16']:Object.keys(RATIO);
  vs.forEach((v,vi)=>{const A=v.c.width/v.c.height,subs=v.subs=v.objs.filter(o=>o.imp>.18);
    const so=(v.z?.objs.length?[]:solids(v.m)).filter(s=>!subs.some(o=>iou(o,s)>.35||inside(s,o)>.7));subs.push(...so);for(const p of peaks(v.m))if(!(v.z&&v.m.U[Math.min(v.m.h-1,(p.y+p.h/2)*v.m.h|0)*v.m.w+Math.min(v.m.w-1,(p.x+p.w/2)*v.m.w|0)]>.4)&&!so.some(s=>inside(p,s)>.5))subs.push(p);
    // grupos de personas como un solo sujeto
    const ps=v.objs.filter(o=>o.kind==='persona'&&o.h>.12);if(ps.length>1){const x=Math.min(...ps.map(o=>o.x)),y=Math.min(...ps.map(o=>o.y));subs.push({x,y,w:Math.max(...ps.map(o=>o.x+o.w))-x,h:Math.max(...ps.map(o=>o.y+o.h))-y,name:'el grupo',kind:'grupo',imp:.95})}
    for(const ratio of ratios)for(const size of[1,.88,.75,.64,.54,.45]){const r=RATIO[ratio]/A,w=r>1?size:size*r,h=r>1?size/r:size;if(w<.3||h<.3)continue;const seen=new Set(),add=(x,y)=>{x=clamp(x,0,1-w);y=clamp(y,0,1-h);const key=Math.round(x*40)+','+Math.round(y*40);if(seen.has(key))return;seen.add(key);const b={x,y,w,h},j=judge(v,b,ratio,site,goal,subs);all.push({b,ratio,vi,...j})};
      for(let i=0;i<4;i++)for(let k=0;k<4;k++)add((1-w)*i/3,(1-h)*k/3);
      for(const o of subs){const cx=o.x+o.w/2,cy=o.kind==='persona'?o.y+o.h*.18:o.y+o.h/2;for(const fx of[1/3,.5,2/3])for(const fy of[1/3,.5,2/3])add(cx-w*fx,cy-h*fy)}
      if(v.m.hz)for(const f of[1/3,2/3])for(let i=0;i<3;i++)add((1-w)*i/2,v.m.hz.y-h*f)}
    // recortes a medida del protagonista: apoyados justo encima de lo que afea y ceñidos a sus lados
    for(const o of v.z?.objs||[])if(o.imp>.5)for(const ratio of ratios){const r=RATIO[ratio]/A,t=[];for(let h=.3;h<=1;h+=.03){const w=h*r;if(w<Math.max(.3,o.w)||w>1)continue;
      for(const by of[v.z.line-.012,v.z.line-.04,o.y+o.h,o.y+o.h*.85])for(const x of[o.x-.01,o.x-.04,o.x+o.w/2-w/3,o.x+o.w/2-w/2,o.x+o.w/2-w*2/3,o.x+o.w-w+.01]){const b={x:clamp(x,0,1-w),y:clamp(by-h,0,1-h),w,h};if(b.y>o.y-.004||b.x>o.x+.012||b.x+w<o.x+o.w-.012)continue;all.push({b,ratio,vi,...judge(v,b,ratio,site,goal,subs)})}}}});
  const ugly=a=>{const v=vs[a.vi];return v.z?Math.max(0,v.m.Iu(a.b)/(a.b.w*a.b.h*v.m.w*v.m.h)-(a.perdona||0)):0};
  // una foto de cielo o pared lisos, sin nada dentro, no es una foto
  const vacia=a=>{const H=vs[a.vi].hueco;if(H&&Math.max(a.b.w*H.w,a.b.h*H.h)<.34)return true;const m=vs[a.vi].m,n=a.b.w*a.b.h*m.w*m.h;return a.tipo==='fondo'&&!m.hz?m.Ic(a.b)>n*.9&&m.Ie(a.b)<n*7:m.Ic(a.b)>n*.985&&m.Ie(a.b)<n*5};
  for(let i=all.length;i--;)if(vacia(all[i])){all[i]=all.at(-1);all.pop()}
  // elegir la mejor y luego alternativas distintas
  // la guía manda: cada propuesta tiene que encajar en una receta
  const sharp=Math.min(...vs.map(v=>v.blur));
  for(const a of all){const q=recipe(vs[a.vi],a,site);a.R=q.R;a.fit=q.fit;a.rule=a.score*.7+q.fit*1.1-(q.fit<.3?.6:0)-clamp(vs[a.vi].blur-sharp-.04,0,.4)*5}
  // finalistas variados, y nota del modelo entrenado con fotos valoradas por personas
  all.sort((a,b)=>b.rule-a.rule);const fin=[];for(const a of all){if(fin.length>=(views.length>1?26:20))break;if(!a.R)continue;if(fin.some(b=>b.vi===a.vi&&b.ratio===a.ratio&&iou(a.b,b.b)>.7)||fin.filter(b=>b.R===a.R).length>4)continue;fin.push(a)}
  vs.forEach((v,vi)=>{let l=vistas(v,vi,ratios,site,v.subs);if(!l.length&&v.z?.prot?.length)l=vistas(v,vi,ratios,site,v.subs,true).map(a=>({...a,floja:true}));fin.push(...l.filter(a=>!vacia(a)))});
  const nada=()=>({scene:SITE[site.id]+'.',move:MOVE[site.id],shots:[],...(vs.some(v=>v.hueco)?{aviso:PEGATE[0].toUpperCase()+PEGATE.slice(1)}:{}),soft:sharp>SOFT});
  if(!fin.length)return nada();
  const estorba=a=>{const m=vs[a.vi].m,N=a.b.w*a.b.h*m.w*m.h;return!!m.Ih&&(m.Ih(a.b)/N>(a.floja?.06:.004)||vs[a.vi].z.prot.length>0&&m.It(a.b)/N>.22)},parte=a=>!a.tipo&&vs[a.vi].z?.interior&&estorba(a)||(!a.tipo&&vs[a.vi].z?.interior?vs[a.vi].z.prot.some(o=>{const q=o.forma.I(a.b)/(o.forma.area*vs[a.vi].m.w*vs[a.vi].m.h);return q>.05&&(q<.93||!!o.partido)})||(vs[a.vi].z.prot.length&&!vs[a.vi].z.prot.some(o=>inside(o,a.b)>.9)):!a.tipo&&[...(vs[a.vi].z?.objs||[]),vs[a.vi].z?.casa].filter(Boolean).some(o=>o.imp>.45&&inside(o,a.b)>.04&&(o.x<a.b.x-.02||o.x+o.w>a.b.x+a.b.w+.02||o.y<a.b.y-.02)));
  const asoma=a=>{const v=vs[a.vi];return v.z?v.m.Ia(a.b)/(a.b.w*a.b.h*v.m.w*v.m.h):0},hay=fin.some(a=>asoma(a)>=.004&&a.fit>.5&&a.main?.o.zona);
  // puntuar cuesta: lo que ya se sabe que no vale no llega al modelo
  const vale=fin.filter(a=>asoma(a)<.004&&!parte(a)&&(a.tipo||a.fit>.35));if(!vale.length&&vs.every(v=>v.z?.interior))return{scene:SITE[site.id]+'.',move:'',shots:[],aviso:(tapan(vs[0])||'desde aquí solo veo muebles por medio, no hay una foto limpia. Sube el móvil o apunta a algo bonito: un cuadro, una planta, una lámpara, una ventana.').replace(/^./,q=>q.toUpperCase()),soft:sharp>SOFT};
  if(vale.length>4||vale.length&&vs.some(v=>v.z?.interior))fin.splice(0,fin.length,...vale);
  for(let i=0;i<fin.length;i++){const a=fin[i],v=vs[a.vi];a.ae=ai?beauty(v.c,a.b):0;a.blur=blurOf(v.c,v.c.width,v.c.height,a.b);if(i%4===3)await new Promise(r=>setTimeout(r))}
  const mu=fin.reduce((s,a)=>s+a.ae,0)/fin.length,sd=Math.sqrt(fin.reduce((s,a)=>s+(a.ae-mu)**2,0)/fin.length)||1;
  for(const a of fin)a.score=a.rule+.32*clamp((a.ae-mu)/Math.max(sd,.08),-2,2)-clamp(a.blur-sharp-.08,0,.4)*3;
  // fuera lo que deja asomar algo por el borde, siempre que haya alternativas limpias
  const limpias=fin.filter(a=>asoma(a)<.004&&!(vs[a.vi].z?.interior&&parte(a))&&(a.tipo||a.fit>.35)&&a.score>(a.tipo&&vs[a.vi].z?.interior?.15:.6)),sucias=limpias.length&&hay;
  const pool=limpias.length?limpias:fin,pick=[],top=Math.max(...pool.map(a=>a.score)),good=pool.filter(a=>a.score===top||(a.tipo&&vs[a.vi].z?.interior?a.score>=.15:a.score>=Math.max(.6,top*.4)&&a.fit>.35)),mejor=good.find(a=>a.score===top),fea=ugly(mejor)+(mejor.perdona||0);
  // una alternativa claramente más fea que la mejor, o que parte al protagonista sin querer, no aporta nada
  for(let i=good.length;i--;)if((ugly(good[i])>Math.max(.07,fea+(vs[good[i].vi].z?.interior?.3:.04))||parte(good[i]))&&good.length>1)good.splice(i,1);
  // variedad: primero una de cada tipo de foto; repetir tipo solo si enseña otra cosa
  const q_=(p,a)=>p.vi===a.vi?iou(p.b,a.b):0;
  const tipo=clave;while(pick.length<8){let b=null,bs=-9;for(const a of good){if(pick.includes(a))continue;let s=a.score;for(const p of pick){if(p.vi===a.vi){const q=iou(p.b,a.b),same=tipo(p)===tipo(a);if(q>(same?.3:p.tipo||a.tipo?.68:.62))s-=9;s-=q*.8}if(tipo(p)===tipo(a))s-=a.tipo?9:.7;if(q_(p,a)>.5&&['recorte','tejado'].includes(p.tipo)&&['recorte','tejado'].includes(a.tipo)||q_(p,a)>.55&&(p.tipo==='entero'||a.tipo==='entero'))s-=9;if(p.tipo&&p.tipo===a.tipo)s-=.2;if(p.ratio===a.ratio)s-=.08;if(p.type===a.type)s-=.08}if(s>bs){bs=s;b=a}}
    if(!b||bs<(pick.length<5?-.6:0))break;pick.push(b)}
  // último retoque: desplazar el encuadre lo justo para sacar lo que asoma, sin tocar al protagonista
  for(const a of pick){const v=vs[a.vi],o=a.main?.o;if(!v.z||!o?.zona||a.tipo)continue;const I=v.m.Ia,b=a.b;let best=b,m0=I(b);if(!m0)continue;const keep=m0*.75;for(const x of[o.x-.008,o.x-.025,o.x+o.w+.008-b.w,o.x+o.w+.025-b.w]){if(x<0||x+b.w>1||Math.abs(x-b.x)>.09||x>o.x||x+b.w<o.x+o.w)continue;const c={...b,x},q=I(c);if(q<keep&&q<m0){m0=q;best=c}}a.b=best}
  pick.sort((a,b)=>b.score-(b.resta||0)-a.score+(a.resta||0));
  if(!pick.length)return nada();
  const lead=pick[0],L0=light(vs[lead.vi].m,lead.main?.o.kind!=='punto'?lead.main?.o:null),used={};
  const shots=pick.map(j=>{const v=vs[j.vi],R=j.R,L=light(v.m,j.main&&j.main.o.kind!=='punto'?j.main.o:null),A=v.c.width/v.c.height;const nom=j.main?.o.name||'el motivo',fem=/^la /.test(nom),lim=s=>s.replace('{M}',fem?'Media':'Medio').replace('{el}',nom);let t=lim(R.n).replace('{s}',j.main?.o.name?.replace(/^(el|la) /,'')||'árbol');if(nom==='el motivo')t={'Medio motivo':'A la mitad','Detalle de motivo':'Detalle','motivo de cerca':'De cerca','motivo con aire':'Con aire'}[t]??t;t=t[0].toUpperCase()+t.slice(1);if(used[t])t+=RATIO[j.ratio]>1?', en horizontal':RATIO[j.ratio]<1?', en vertical':', en cuadrado';for(let n=2,b=t;used[t];n++)t=b+' '+n;used[t]=1;
    const H=v.hueco||{x:0,y:0,w:1,h:1},tips=[lim(R.how)],fuera=v.z&&v.m.Iu(j.b)/(j.b.w*j.b.h*v.m.w*v.m.h)<.2?Object.entries(v.z.name).filter(q=>q[1]>.02&&(q[0]==='lo que asoma por el borde'?v.m.Ia(j.b)/(j.b.w*j.b.h*v.m.w*v.m.h)<.004:q[0]==='la zona en sombra'||q[0]==='los objetos sueltos'?v.m.Iu(j.b)/(j.b.w*j.b.h*v.m.w*v.m.h)<.05:v.m.cosa(q[0])(j.b,v.m.w,v.m.h)<.05)).sort((a,b)=>b[1]-a[1]).slice(0,2).map(q=>q[0]):[];if(v.hueco)tips.push('deja fuera lo negro de la ventana');else if(v.cable)tips.push('deja fuera los cables');else if(fuera.length)tips.push('deja fuera '+fuera.join(' y '));if((v.hueco?views[j.vi].width<views[j.vi].height:A<1)&&RATIO[j.ratio]>=1.5)tips.push('gira el móvil en horizontal');if(LUZ[L.id]&&R.n!=='Silueta')tips.push(LUZ[L.id]);
    return{view:j.vi+1,title:t,angle:R.ang+'. '+PLANO[j.type][0].toUpperCase()+PLANO[j.type].slice(1),ratio:j.ratio,x:(H.x+j.b.x*H.w)*100,y:(H.y+j.b.y*H.h)*100,w:j.b.w*H.w*100,h:j.b.h*H.h*100,how:tips.join('; ')+'.',why:R.why+'.',avoid:R.no,tipo:j.tipo,score:j.score,fit:j.fit,ae:j.ae}});
  const sub=vs[lead.vi].objs[0];
  return{scene:`${SITE[site.id]}${sub&&sub.imp>.4&&sub.name!=='el motivo'&&!['retrato','grupo'].includes(site.id)?', con '+(sub.kind==='persona'?'gente':sub.name):''}; ${L0.txt}.`,move:(vs[lead.vi].hueco?PEGATE:tapan(vs[lead.vi])||(sucias?'da un paso adelante o a un lado para librarte de lo que asoma por los bordes, y podrás sacar también el plano entero.':pick.length<3&&lead.main?.o.name&&lead.main.o.w*lead.main.o.h>.3?'aléjate un par de pasos y vuelve a escanear: con más sitio alrededor saldrán más fotos distintas.':molesta(vs[lead.vi],lead)))||MOVE[site.id],shots,soft:sharp>SOFT,debug:{site,votes:vs.map(v=>v.vote),fea:pick.map(a=>+ugly(a).toFixed(3)),objs:vs.map(v=>v.objs.map(o=>o.name)),hz:vs.map(v=>v.m.hz),n:all.length,blur:vs.map(v=>+v.blur.toFixed(3))}}};
export{PLACE,beauty,look,ADE};
