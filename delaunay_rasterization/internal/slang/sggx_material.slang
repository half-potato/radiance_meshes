// Differentiable counterpart of renderer/sggx_energy.py, same 32 Sobol samples.
import sggx_samples;

[Differentiable]
float3 sggx_phase(float3 n, float3 l, float3 v, float roughness, float3 f0)
{
    float3 hv=l+v;
    if(dot(hv,hv)<=1e-20 || length(n)<0.5) return float3(0.0);
    float3 h=normalize(hv);
    float r=clamp(roughness,0.04,1.0);
    float a2=r*r*r*r;
    float nh=clamp(dot(n,h),-1.0,1.0);
    float3 t=cross(n,h);
    float den=dot(t,t)+a2*nh*nh;
    float density=a2/(3.141592653589793*max(den*den,1e-20));
    float nv=clamp(dot(n,v),-1.0,1.0);
    float projected=sqrt(max(nv*nv+a2*(1.0-nv*nv),1e-20));
    float x=1.0-clamp(dot(v,h),0.0,1.0);
    return (f0+(1.0-f0)*(x*x*x*x*x))*(density/(4.0*projected));
}

[Differentiable]
float sggx_diffuse(float3 n, float3 l, float3 v, float roughness)
{
    if(length(n)<0.5) return 0.0;
    float r=clamp(roughness,0.04,1.0);
    float a=r*r;
    float3 axis=normalize(a*v+(1.0-a)*dot(n,v)*n);
    float3 helper=abs(axis.z)>0.99 ? float3(0,1,0) : float3(0,0,1);
    float3 tangent=normalize(cross(helper,axis));
    float3 bitangent=cross(axis,tangent);
    float total=0.0;
    [MaxIters(32)]
    for(int i=0;i<32;i++) {
        float2 uv=sggx_uv[i];
        float phi=6.283185307179586*uv.y;
        float3 u=sqrt(uv.x)*(cos(phi)*tangent+sin(phi)*bitangent)+sqrt(1.0-uv.x)*axis;
        float3 m=normalize(a*u+(1.0-a)*dot(n,u)*n);
        float cv=clamp(dot(m,v),0.0,1.0);
        float cl=clamp(dot(m,l),0.0,1.0);
        float x=1.0-cv;float y=1.0-cl;
        total+=(1.0-x*x*x*x*x)*(1.0-y*y*y*y*y)*cl;
    }
    return total*(21.0/(20.0*3.141592653589793*32.0));
}
