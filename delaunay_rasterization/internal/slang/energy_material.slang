// Same tables and reciprocal closure as renderer/energy_material.py.
import ggx_energy_data;
import flash_material;

[Differentiable]
float4 energy_lookup(float roughness, float cosine)
{
    float rr=(clamp(roughness,0.04,1.0)-0.04)*(64.0/0.96);
    float cc=clamp(cosine,0.0,1.0)*64.0;
    int ri=min(int(floor(rr)),63), ci=min(int(floor(cc)),63);
    float tr=rr-float(ri), tc=cc-float(ci);
    int i=ri*65+ci;
    float eu=lerp(lerp(ENERGY_UNIT[i],ENERGY_UNIT[i+1],tc),lerp(ENERGY_UNIT[i+65],ENERGY_UNIT[i+66],tc),tr);
    float ez=lerp(lerp(ENERGY_ZERO[i],ENERGY_ZERO[i+1],tc),lerp(ENERGY_ZERO[i+65],ENERGY_ZERO[i+66],tc),tr);
    float au=lerp(ENERGY_UNIT_AVG[ri],ENERGY_UNIT_AVG[ri+1],tr);
    float az=lerp(ENERGY_ZERO_AVG[ri],ENERGY_ZERO_AVG[ri+1],tr);
    return float4(eu,ez,au,az);
}

[Differentiable]
float3 energy_compensation(float3 f0,float averageUnit)
{
    float3 fav=f0+(1.0-f0)/21.0;
    return fav*fav*averageUnit/max(1.0-fav*(1.0-averageUnit),float3(1e-6));
}

[Differentiable]
void energy_brdf(float3 n,float3 l,float3 v,float roughness,float3 f0,float3 albedo,
                 out float3 diffuse,out float3 specular)
{
    diffuse=float3(0); specular=float3(0);
    float nl=dot(n,l),nv=dot(n,v);
    if(nl<=0.0 || nv<=0.0 || length(n)<0.5) return;
    float4 li=energy_lookup(roughness,nl),lo=energy_lookup(roughness,nv);
    float3 C=energy_compensation(f0,li.z);
    float3 ei=clamp(f0*li.x+(1.0-f0)*li.y+C*(1.0-li.x),0.0,1.0);
    float3 eo=clamp(f0*lo.x+(1.0-f0)*lo.y+C*(1.0-lo.x),0.0,1.0);
    float3 average=clamp(f0*li.z+(1.0-f0)*li.w+C*(1.0-li.z),0.0,1.0);
    float3 h=(l+v)/max(length(l+v),1e-8);
    float fc=pow(1.0-clamp(dot(l,h),0.0,1.0),5.0);
    float3 F=f0+(1.0-f0)*fc;
    float3 ms=C*(1.0-li.x)*(1.0-lo.x)/(3.141592653589793*max(1.0-li.z,1e-6));
    specular=F*flash_ggx_unit(n,l,v,roughness)+ms;
    diffuse=albedo*(1.0-ei)*(1.0-eo)/(3.141592653589793*max(1.0-average,float3(1e-6)));
}
