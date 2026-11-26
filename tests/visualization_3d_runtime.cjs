/* 在 Node vm 中执行真实页面脚本；只替代 DOM、Canvas 与 GPU 接口。
 * 本工具不启动浏览器、不打开 URL，也不声称验证截图或真实 GPU 着色结果。
 * Mock GL 会检查每次 draw 的属性数组和缓冲区边界，捕获跨帧状态残留。
 */
'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const directory=process.argv[2];
const html=fs.readFileSync(path.join(directory,'leoRouting3DWebUI.html'),'utf8');
let objectId=0;
const elements=new Map(),labels=new Map();

class Target {
    constructor(){this.listeners=new Map();}
    addEventListener(type,callback,options={}){
        const capture=options===true||Boolean(options.capture);
        if(!this.listeners.has(type))this.listeners.set(type,[]);
        this.listeners.get(type).push({callback,capture});
    }
    removeEventListener(type,callback){this.listeners.set(type,(this.listeners.get(type)||[]).filter(item=>item.callback!==callback));}
    dispatch(type,values={}){
        const event={type,target:this,defaultPrevented:false,stopped:false,...values,
            preventDefault(){this.defaultPrevented=true;},stopImmediatePropagation(){this.stopped=true;}};
        // 与浏览器相同，捕获监听先于普通目标监听，即使其注册顺序更晚。
        for(const item of [...(this.listeners.get(type)||[])].sort((a,b)=>Number(b.capture)-Number(a.capture))){
            item.callback.call(this,event);if(event.stopped)break;
        }
        if(!event.stopped&&typeof this['on'+type]==='function')this['on'+type](event);
        return event;
    }
}

function context2D(){
    // 文本及路径调用只记录可执行性；不会生成屏幕图像。
    return new Proxy({measureText:text=>({width:String(text).length*7}),
        createLinearGradient:()=>({addColorStop(){}})},
        {get(target,key){return key in target?target[key]:(...args)=>undefined;}});
}

class Element extends Target {
    constructor(tag='div'){
        super();this.tagName=tag.toUpperCase();this.style={};this.dataset={};this.children=[];
        this.value='';this.checked=false;this.disabled=false;this.width=300;this.height=150;
        this._classes=new Set();this._id='';this._captured=new Set();
        this.classList={add:(...names)=>names.forEach(n=>this._classes.add(n)),
            remove:(...names)=>names.forEach(n=>this._classes.delete(n)),contains:n=>this._classes.has(n),
            toggle:n=>{if(this._classes.has(n)){this._classes.delete(n);return false;}this._classes.add(n);return true;}};
    }
    set id(value){this._id=value;elements.set(value,this);}get id(){return this._id;}
    set className(value){this._classes=new Set(value.split(/\s+/).filter(Boolean));}
    get className(){return [...this._classes].join(' ');}
    setAttribute(name,value){if(name==='id')this.id=value;else this[name]=value;}
    appendChild(child){this.children.push(child);return child;}append(...children){this.children.push(...children);}
    insertBefore(child){return this.appendChild(child);}before(){}
    replaceChildren(...children){this.children=[...children];if(this.tagName==='SELECT')this.value=children[0]?.value??'';}
    add(option){this.children.push(option);if(this.children.length===1)this.value=option.value;}
    getBoundingClientRect(){return {left:0,top:0,width:this.id==='sidebar'?340:1280,height:800};}
    getContext(kind){if(kind==='2d')return this._context??(this._context=context2D());if(kind==='webgl')return gl;return null;}
    setPointerCapture(id){this._captured.add(id);}hasPointerCapture(id){return this._captured.has(id);}
    releasePointerCapture(id){this._captured.delete(id);}showModal(){this.open=true;}close(){this.open=false;}
}

// 只登记真实页面里出现的 ID；拼错 ID 会直接失败，而不是悄悄创建假的控件。
for(const match of html.matchAll(/<([a-z][a-z0-9]*)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)){
    const node=new Element(match[1]);node.id=match[3];
    const attrs=match[2],value=attrs.match(/\bvalue="([^"]*)"/);
    if(value)node.value=value[1];node.checked=/\bchecked\b/.test(attrs);
    const classes=attrs.match(/\bclass="([^"]*)"/);if(classes)node.className=classes[1];
}
for(const match of html.matchAll(/<label\b[^>]*\bfor="([^"]+)"[^>]*>/gi))labels.set(match[1],new Element('label'));

const calls=[],matrices=[];let activeProgram=null,arrayBuffer=null,indexBuffer=null,frame=0;
const enabled=new Set(),pointers=new Map();
let depthEnabled=false,writeDepth=true,lastViewport=[];
const gl={};
for(const [i,name] of ['VERTEX_SHADER','FRAGMENT_SHADER','COMPILE_STATUS','LINK_STATUS','ARRAY_BUFFER','ELEMENT_ARRAY_BUFFER',
    'STATIC_DRAW','DYNAMIC_DRAW','FLOAT','UNSIGNED_SHORT','TRIANGLES','POINTS','RGBA','UNSIGNED_BYTE','TEXTURE_2D',
    'TEXTURE_WRAP_S','TEXTURE_WRAP_T','CLAMP_TO_EDGE','TEXTURE_MIN_FILTER','TEXTURE_MAG_FILTER','LINEAR',
    'UNPACK_FLIP_Y_WEBGL','MAX_TEXTURE_SIZE','MAX_VERTEX_ATTRIBS','DEPTH_TEST','LEQUAL','BLEND','SRC_ALPHA',
    'ONE_MINUS_SRC_ALPHA','TEXTURE0'].entries())gl[name]=i+1;
gl.COLOR_BUFFER_BIT=0x4000;gl.DEPTH_BUFFER_BIT=0x100;
Object.assign(gl,{
    createShader:type=>({id:++objectId,type}),shaderSource(shader,source){shader.source=source;},compileShader(){},
    getShaderParameter:()=>true,getShaderInfoLog:()=>'',
    createProgram:()=>({id:++objectId,shaders:[],attributes:[],uniforms:{}}),
    attachShader(prog,shader){prog.shaders.push(shader);},
    linkProgram(prog){prog.attributes=Array.from(prog.shaders.find(s=>s.type===gl.VERTEX_SHADER).source.matchAll(/attribute\s+\w+\s+(\w+)/g),m=>m[1]);},
    getProgramParameter:()=>true,getProgramInfoLog:()=>'',
    createBuffer:()=>({id:++objectId,data:[],bytes:0}),
    bindBuffer(type,buffer){if(type===gl.ARRAY_BUFFER)arrayBuffer=buffer;else if(type===gl.ELEMENT_ARRAY_BUFFER)indexBuffer=buffer;},
    bufferData(type,data){
        const buffer=type===gl.ARRAY_BUFFER?arrayBuffer:indexBuffer;
        assert.ok(buffer,'bufferData 必须先绑定缓冲区');buffer.data=Array.from(data);buffer.bytes=data.byteLength;
        assert.ok(buffer.data.every(Number.isFinite),'顶点缓冲区出现 NaN/Infinity');
    },
    createTexture:()=>({id:++objectId}),bindTexture(){},texImage2D(){},texParameteri(){},pixelStorei(){},activeTexture(){},
    getParameter(key){if(key===gl.MAX_VERTEX_ATTRIBS)return 8;if(key===gl.MAX_TEXTURE_SIZE)return 4096;return null;},
    getAttribLocation:(prog,name)=>prog.attributes.indexOf(name),
    enableVertexAttribArray(location){assert.ok(location>=0);enabled.add(location);},
    disableVertexAttribArray(location){enabled.delete(location);},
    vertexAttribPointer(location,size,type,normalized,stride,offset){pointers.set(location,{buffer:arrayBuffer,size,stride:stride||size*4,offset});},
    useProgram(prog){activeProgram=prog;},
    getUniformLocation:(prog,name)=>({prog,name}),
    uniformMatrix4fv(location,transpose,matrix){
        assert.equal(transpose,false);assert.equal(matrix.length,16);assert.ok(Array.from(matrix).every(Number.isFinite));
        location.prog.uniforms[location.name]=Array.from(matrix);
        matrices.push({frame,prog:location.prog.id,value:Array.from(matrix)});
    },
    uniform1i(){},uniform1f(){},uniform2f(){},
    viewport(...values){lastViewport=values;},clearColor(){},clear(){frame++;},
    enable(flag){if(flag===gl.DEPTH_TEST)depthEnabled=true;},disable(flag){if(flag===gl.DEPTH_TEST)depthEnabled=false;},
    depthFunc(){},blendFunc(){},depthMask(value){writeDepth=value;},
    drawElements(mode,count,type,offset){
        assert.ok(indexBuffer);assert.ok(indexBuffer.bytes>=offset+count*2);
        validateDraw(Math.max(...indexBuffer.data.slice(offset/2,offset/2+count)),mode,count,'indexed');
    },
    drawArrays(mode,start,count){validateDraw(start+count-1,mode,count,'array');},
});

function validateDraw(maxIndex,mode,count,kind){
    assert.ok(activeProgram);assert.ok(count>0);
    assert.deepEqual([...enabled].sort(),activeProgram.attributes.map((_,i)=>i),
        '切换着色程序后仍启用了其他程序的顶点属性');
    for(const location of enabled){
        const pointer=pointers.get(location);assert.ok(pointer?.buffer);
        assert.ok(pointer.offset+maxIndex*pointer.stride+pointer.size*4<=pointer.buffer.bytes,
            `顶点属性 ${location} 越界：缓冲区 ${pointer.buffer.bytes} bytes，最大索引 ${maxIndex}`);
    }
    calls.push({frame,kind,count,mode,program:activeProgram.id,depthEnabled,writeDepth,
        firstVertex:pointers.get(0).buffer.data.slice(0,5),viewport:[...lastViewport]});
}

const windowTarget=new Target();
const sandbox={console,document:{hidden:false,getElementById:id=>{assert.ok(elements.has(id),`页面缺少 ID ${id}`);return elements.get(id);},
    createElement:tag=>new Element(tag),createTextNode:text=>({textContent:text}),
    querySelector:query=>{const match=query.match(/^label\[for="([^"]+)"\]$/);assert.ok(match&&labels.has(match[1]),query);return labels.get(match[1]);}},
    innerWidth:1280,innerHeight:800,devicePixelRatio:2,
    addEventListener:windowTarget.addEventListener.bind(windowTarget),removeEventListener:windowTarget.removeEventListener.bind(windowTarget),
    Image:class extends Target{constructor(){super();this.complete=true;this.naturalWidth=5400;this.naturalHeight=2700;}},
    Option:class{constructor(text,value){this.textContent=text;this.value=value;}},
    requestAnimationFrame:()=>++objectId,cancelAnimationFrame(){},setInterval:()=>++objectId,clearInterval(){},
    alert(message){throw new Error('意外 alert: '+message);},fetch(){throw new Error('运行测试不允许网络请求');}};
sandbox.window=sandbox;
const context=vm.createContext(sandbox);

// 严格按 HTML 顺序运行：原页面控制逻辑 → 数据适配 → 数学模块 → 三维渲染。
for(const match of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)){
    const external=match[1].match(/\bsrc="([^"]+)"/);
    const code=external?fs.readFileSync(path.join(directory,external[1]),'utf8'):match[2];
    vm.runInContext(code,context,{filename:external?external[1]:'leoRouting3DWebUI.inline.js',timeout:10000});
}
context.runData=input.run;
vm.runInContext('projectInstall([runData]);',context,{timeout:10000});
const initialFrames=frame;
assert.ok(calls.some(c=>c.kind==='indexed'),'没有绘制地球网格');
assert.ok(calls.some(c=>c.mode===gl.POINTS),'没有绘制卫星节点');
assert.ok(elements.get('globeInfo').textContent.includes('72 星'));

// 两次连续重绘必须都合法，且读取相同相机矩阵；捕捉常见的属性状态跨帧泄漏。
vm.runInContext('draw(); draw();',context,{timeout:10000});
assert.equal(frame,initialFrames+2);
const matrixBeforeWheel=matrices[matrices.length-1].value;
const canvas=elements.get('topoCanvas');
const viewBefore=vm.runInContext('JSON.stringify(view)',context);
const wheel=canvas.dispatch('wheel',{deltaY:-120,clientX:800,clientY:400});
assert.equal(wheel.defaultPrevented,true);assert.equal(wheel.stopped,true);
assert.notDeepEqual(matrices[matrices.length-1].value,matrixBeforeWheel,'滚轮没有改变三维相机');
assert.equal(vm.runInContext('JSON.stringify(view)',context),viewBefore,'滚轮错误触发了旧二维缩放');

// 指针拖动应改变观察方向，释放后必须解除捕获。
const matrixBeforeDrag=matrices[matrices.length-1].value;
canvas.dispatch('pointerdown',{pointerId:1,clientX:800,clientY:400});
canvas.dispatch('pointermove',{pointerId:1,clientX:860,clientY:420});
canvas.dispatch('pointerup',{pointerId:1,clientX:860,clientY:420});
assert.equal(canvas.hasPointerCapture(1),false);
assert.notDeepEqual(matrices[matrices.length-1].value,matrixBeforeDrag,'拖动没有旋转相机');
const viewportBefore=[...lastViewport];
vm.runInContext('toggleSidebar();',context);
assert.ok(elements.get('sidebar').classList.contains('collapsed'));
assert.equal(lastViewport[0],0);assert.ok(lastViewport[2]>viewportBefore[2]);
vm.runInContext('toggleSidebar();',context);
assert.equal(lastViewport[0],680);

// 透视开关只对轨道对象跳过地球深度检测，地球自身仍需正常写深度。
elements.get('globeXray').checked=true;elements.get('globeXray').dispatch('change');
assert.ok(calls.filter(c=>c.frame===frame&&c.mode===gl.POINTS).every(c=>!c.depthEnabled));
assert.ok(calls.filter(c=>c.frame===frame&&c.kind==='indexed').every(c=>c.depthEnabled&&c.writeDepth));
elements.get('globeXray').checked=false;elements.get('globeXray').dispatch('change');
assert.ok(calls.filter(c=>c.frame===frame&&c.mode===gl.POINTS).every(c=>c.depthEnabled));

// 更新仿真时间后必须重建节点缓冲，不能只转动静态地球而保留旧卫星位置。
const firstPointBefore=calls.findLast(c=>c.mode===gl.POINTS).firstVertex;
vm.runInContext('currentTime=new Date(currentTime.getTime()+5000);updateFrame();',context);
assert.notDeepEqual(calls.findLast(c=>c.mode===gl.POINTS).firstVertex,firstPointBefore);

// 配置半径变化时重建显示椭球；首顶点是南极，z 应是 WGS84 极半径/配置半径。
vm.runInContext('projectScenario.constellation.earth_radius_km=6400;draw();',context);
const polarVertex=calls.findLast(c=>c.kind==='indexed').firstVertex;
assert.ok(Math.abs(polarVertex[2]+6378.137*(1-1/298.257223563)/6400)<1e-6);
assert.ok(calls.every(c=>c.count>0));
console.log(JSON.stringify({frames:frame,drawCalls:calls.length,satelliteCount:input.run.scenario.constellation.planes*input.run.scenario.constellation.satellites_per_plane,
    assertions:['whole_page_initialization','consecutive_frames','vertex_bounds','wheel_capture','pointer_rotation','sidebar_viewport','depth_toggle','time_update','radius_rebuild']}));
