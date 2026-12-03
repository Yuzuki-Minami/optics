export default async function ({presentation,input}) {
 const blue='#164C91', gray='#4B6174', orange='#A9532B';
 function text(s,name,words,x,y,w,h,size=22,bold=false,color=blue){
  let t=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
  t.text=words;t.text.style={typeface:'华文中宋',fontSize:size,bold,color,insets:0};return t;
 }
 function box(s,name,words,x,y,w,h){let t=s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:'#EDF3FC',line:{style:'solid',fill:'#C5D8EE',width:1}});t.text=words;t.text.style={typeface:'华文中宋',fontSize:24,bold:true,color:blue,alignment:'center',verticalAlignment:'middle'};return t;}
 function notes(s,cues,sources){s.speakerNotes.text=[{runs:[{run:'Notes',style:{bold:true}}]},...cues.map(run=>({bulletCharacter:'•',runs:[run]})),{runs:[]},{runs:[]},{runs:[{run:'Sources',style:{bold:true}}]},...sources.map(run=>({bulletCharacter:'•',runs:[run]}))];}
 async function base(title){
  const s=presentation.slides.addCopy(presentation.slides.getItem(6).copy());
  let n=presentation.slides.items.length;
  let r=await presentation.inspect({select:`$.slides[${n-1}].elements[*]`,include:['id','kind','text','position']});
  for(const e of r.records){
   if(e.text==='7')presentation.resolve(e.id).text=String(n);
   else if(e.text==='02')presentation.resolve(e.id).text='03';
   else if(e.position.top===44){let h=presentation.resolve(e.id);h.text=title;h.name='Title';}
   else if(e.position.top>=120&&e.position.top<660) presentation.delete(e.id);
  }
  return s;
 }
 if(input.batch===1){
  let s=await base('从模板相关到 PDE：直接计算初值的时间演化');
  text(s,'Subtitle','给定初始分布 u₀，求指定时刻 t 的完整空间解 u(t)',66,132,1140,42,26,true);
  text(s,'Equation','u(t) = ℱ⁻¹ [ Hₜ(k) ℱ[u₀] ]       Hₜ(k) = exp[t L(ik)]',88,198,1110,72,32,true);
  const labels=['输入初值 u₀','Fourier 变换','频域调制 Hₜ','逆变换得到 u(t)'];
  labels.forEach((v,i)=>{box(s,'计算步骤 '+i,v,66+i*294,310,260,88);if(i<3)text(s,'连接 '+i,'→',332+i*294,330,28,45,26,true);});
  text(s,'Panel heading','更换调制函数，即可切换方程',66,445,550,42,26,true);
  text(s,'Body','热传导改变各频率的幅值\n自由薛定谔演化改变各频率的相位',66,499,550,90,24);
  text(s,'Panel heading','一次算子作用到达目标时刻',660,445,550,42,26,true);
  text(s,'Body','线性常系数问题无需逐时间步推进\n电子 Fourier 谱法也能直接计算',660,499,550,90,24);
  text(s,'Takeaway','研究重点：把可复用的空间演化算子落实为光学计算模块',66,615,1140,42,24,true);
  notes(s,['建议讲解45秒。前面的系统输出模板相关功率，这里进一步要求输出完整复场。初值是一次计算的数据，频域调制函数定义所求方程及演化时间。','直接计算终态来自线性常系数算子的谱表示，并非光学独有算法优势。潜在优势需要从物理并行性和多波长复用检验。','流程中的逆变换、复振幅调制和复场读出仍为新增理想模块。'],['用户提供的 Cauchy 问题推导；二轮/PDE交互求解器/solver.py 与使用说明.md']);
  s=await base('薛定谔算例：求一个高斯波包如何自由展开');
  text(s,'Equation','iℏ ∂ₜu = −(ℏ²/2m) Δu       u(0,x,y) = exp[−(x²+y²)]',66,125,1140,58,28,true);
  text(s,'Subtitle','ℏ = m = 1，目标时刻 t = 1，计算光波长 580.5 nm',66,187,1140,35,22,false,gray);
  s.images.add({path:'D:/荣誉课题/二轮/PDE交互求解器/示例结果/薛定谔汇报.png',position:{left:66,top:237,width:1140,height:334},fit:'contain'});
  text(s,'Result','复场相对误差 0.0642%     强度相对误差 0.0600%',66,578,1140,42,27,true);
  text(s,'Caption','图示波函数实部；概率密度对应 |u|²。此例检验空间复场的演化计算能力',66,626,1140,36,20,false,gray);
  notes(s,['建议讲解50秒。左图给定初始波包，中图为电子谱参考，右图为六面近轴模型叠加理想新增模块的输出。波包展宽体现自由色散，不是耗散。','H=exp[-iℏt(kx²+ky²)/(2m)]，幅值始终为1。t及坐标使用无量纲单位，580.5 nm是计算载光波长，不是量子粒子的波长。','0.0642417%是补偿后的复场相对L2；0.0599546%是强度相对L2。该截图参数下，未补偿复场误差为166.021%。整体相位和空间相位都计入当前复场指标。','当前结果为二维 ABCD 近轴模型加理想相位补偿、调制和逆变换。参考是有限周期窗口谱解，非完整硬件验收；初值未作概率归一化。'],['用户提供的求解器截图；solver.py 复算：dim=2,n=256,length=12,scale_mm=0.3,nm=580.5,t=1,hbar=m=1，初值 exp(-(x**2+y**2))']);
 } else {
  let s=await base('宽带计算的意义：同一算子同时处理多组初值');
  text(s,'Subtitle','将不同初值编码到不同波长，争取在一次并行传播中得到多组解',66,130,1140,45,25,true);
  const ys=[235,335,435],cs=['#526FA6','#4A9C9B','#A9532B'];
  ys.forEach((y,i)=>{text(s,'波长 '+i,['λ₁','λ₂','λ₃'][i],70,y+20,75,40,28,true,cs[i]);box(s,'输入 '+i,['初值 u₀⁽¹⁾','初值 u₀⁽²⁾','初值 u₀⁽³⁾'][i],160,y,245,75);text(s,'流向左 '+i,'→',437,y+20,40,40,28,true);text(s,'流向右 '+i,'→',797,y+20,40,40,28,true);box(s,'输出 '+i,['解 u⁽¹⁾(t)','解 u⁽²⁾(t)','解 u⁽³⁾(t)'][i],865,y,310,75);});
  box(s,'共同算子','同一演化算子\n\nexp(tℒ)',500,235,270,275);
  text(s,'Applications','应用：随机初值集合模拟、参数反演中的重复前向计算',66,552,1140,42,26,true);
  text(s,'Takeaway','潜在收益来自并行吞吐量；实际优势需计入编码、读出与补偿的成本',66,610,1140,55,23,false,gray);
  notes(s,['建议讲解40秒。求解一个小规模算例还不足以体现光学优势，更值得研究的是同一方程的大批量初值。不同波长独立承载一份数据，输出需按波长分离读出。','成立条件：不同波长实现相同坐标尺度和有效复场算子，且串扰、编码带宽与探测通量满足要求。若想各波长求不同方程，还要实现波长选择性调制。','当前程序按波长分别运行，没有验证真实同步复用、吞吐量或能耗收益。不能用不逐步积分这一点宣称优于CPU/GPU谱法。'],['用户提供的多波长并行 Cauchy 求解设想；求解器使用说明中的模型边界']);
  s=await base('从模拟走向实验：先验证复场，再比较计算收益');
  text(s,'Panel heading','目前已经做到',66,151,540,45,28,true);
  text(s,'Body','复用冻结的六面光路处方\n\n交互切换方程、初值和演化时间\n\n计算复场与强度误差，并核对网格加密',66,222,540,265,24);
  text(s,'Panel heading','实验还需补齐',662,151,540,45,28,true);
  text(s,'Body','输出二次相位的宽带补偿\n\n复振幅调制、逆变换与复场读出\n\n二维全波验证、实物效率与多波长串扰',662,222,540,265,24);
  box(s,'补偿说明','补偿由光路和波长决定，可预先标定并光学执行；同一配置可供不同 PDE 复用',66,510,1140,80);
  text(s,'Takeaway','课题目标：建立可编程宽带 PDE 求解模块，检验其精度与批量计算能力',66,617,1140,42,24,true);
  notes(s,['建议讲解45秒。现有界面把数学可行性与六面处方连接起来，下一步应把模拟中的理想模块变成明确的器件设计。','补偿去除处方所决定的输出二次相位和整体相位，不拟合PDE答案。单一光路及波长下可预先标定复用；一个实际元件是否能同时补偿宽带各波长尚未证明。','原0.8454%验收的是相关功率，不能当作PDE解误差。新二维结果是近轴推广，现有精确角谱接口仅支持一维。不同PDE和输入带宽可能产生不同误差，仍需收敛与稳定性分析。','后续优先比较热传导、自由薛定谔和波动方程，分别检验耗散、幺正和双通道能力，再与CPU/GPU谱法比较端到端吞吐量与能耗。'],['二轮/12.2/核心重设/验收结果.md；二轮/PDE交互求解器/使用说明.md；本次对话关于复场相位及补偿的说明']);
 }
 return {count:presentation.slides.items.length,batch:input.batch};
}
