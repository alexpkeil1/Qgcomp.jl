#model_glm.jl

#= todo: 
1. finish bootstrapping
1. implement "degree" for polynomial, or perhaps msm formula?
=#
####################################################################################
#
# GLM based methods
#
####################################################################################


function QGcomp_glm(formula, data, expnms, q, family, link, breaks, intvals)
    # default to not using quantiles
    QGcomp_glm(
        formula,
        data,
        Symbol.(expnms),
        q,
        family,
        link,
        breaks,
        intvals,
        nothing,
        nothing,
        false,
        fakeid(data),
        nothing,
        QGcomp_weights(),
        Dict{Symbol,Any}()
    )
end



function QGcomp_glm(formula, data, expnms, q, family, link, breaks)
    # default to not using quantiles
    qdata, breaks, intvals = get_dfq(data, expnms; breaks=breaks)
    QGcomp_glm( formula, qdata, Symbol.(expnms), q, family, link, breaks, intvals, )
 end

function QGcomp_glm(formula, data, expnms, q, family, link)
    # default uses quantiles
    qdata, breaks, intvals = get_dfq(data, expnms, q)
    QGcomp_glm(formula, qdata, Symbol.(expnms), q, family, link, breaks, intvals)
end


function QGcomp_glm(formula, data, expnms, q, family)
    qdata, breaks, intvals = get_dfq(data, expnms, q)
    QGcomp_glm(formula, qdata, Symbol.(expnms), q, family, canonicallink(family), breaks, intvals)
end


function Qgcomp_MSM(msmfit, parms, ypredmean, ypred, msmexposure, msmfamily, msmlink, contrasts, msmformula)
    Qgcomp_MSM(
        msmfit,
        parms, 
        ypredmean,
        ypred,
        msmexposure,
        Array{Float64,2}(undef, 0, 0), #bootparm_draws
        Array{Float64,2}(undef, 0, 0), #bootparm_vcov
        Array{Float64,2}(undef, 0, 0), # mean_ypred_draws
        Array{Float64,2}(undef, 0, 0), # mean_ypred_vcov
        Array{Float64,1}(undef, 0),    # mean_ypredmsm::Vector
        Array{Float64,1}(undef, 0),    # ypredmsm::Vector
        Array{Float64,2}(undef, 0,0),  # meanypredmsm_draws
        Array{Float64,2}(undef, 0,0),  # meanypredmsm_vcov
        msmfamily,
        msmlink,
        contrasts,
        msmformula
    )
end


function Qgcomp_MSM(msmfit, parms, ypredmean, ypred, msmfamily, msmlink, contrasts, msmformula)
    Qgcomp_MSM( msmfit, parms, ypredmean, ypred, Array{Float64,1}(undef, 0), msmfamily, msmlink, contrasts, msmformula )
end

#=

using GLM
using Qgcomp, DataFrames, StatsModels, Random
using StatsBase
rng = Xoshiro()

x1 = rand(100, 3)
x = rand(100, 3)
z = rand(100, 3)

xq, _ = Qgcomp.get_xq(x, 4)
y = randn(100) + xq * [.1, .05, 0] + xq .* xq * [.1, 0, 0]

ycount =  rand.(Poisson.(xq * [.1, .05, 0] + xq .* xq * [.1, 0, 0]))

df = DataFrame(hcat(y,ycount,x,z), [:y,:ycount, :x1, :x2, :x3, :z1, :z2, :z3])
knts = [0.5, 1.5, 2.5]
formula = @formula(y~rcs(x1, knts)+x2+x3+z1+z2+z3+z3^2)
formula2 = @formula(ycount~rcs(x1, knts)+x2+x3+z1+z2+z3+z3^2)
formula = @formula(y~rcs(x1, knts)+x2+x3+z1+z2+z3+z3^2)
formula2 = @formula(ycount~x1+x2+x3+z1+z2+z3+z3^2)
expnms = ["x"*string(i) for i in 1:3]


data = merge(df, (knts=knts,))
getindex(data, Symbol.(expnms))
m = Qgcomp.QGcomp_glm(formula, data, Symbol.(expnms), 4, Normal())
m.id = Qgcomp.ID.(collect(1:size(df, 1)))

m2 = Qgcomp.QGcomp_glm(formula2, data, Symbol.(expnms), 4, Normal())


fit_noboot! = Qgcomp.fit_noboot!
_fit_msm = Qgcomp._fit_msm
Qgcomp_MSM = Qgcomp.Qgcomp_MSM
kwargs = Dict(:contrasts => Dict{Symbol,Any}(), :B => 200)

contrasts::Dict{Symbol,<:Any}=Dict{Symbol,Any}()
msmformula = @formula(y~1+mixture + mixture^2 + z1)
msmformula2 = @formula(ycount~1+mixture + mixture^2 + z1)
fit!(m, bootstrap=true, msmformula = @formula(y~1+mixture + mixture^2 + z1), mcsize=300, B=1000)
fit!(m2, bootstrap=true, msmformula = msmformula2, mcsize=300, B=1000)
m
=#

function fit_boot!(rng, m::QGcomp_glm; kwargs...)
    validkwargs = (:mcsize, :iters, :intvals, :msmformula, :degree, :msmlink, :msmfamily, 
                    :rr, :breaks, :B, :contrasts)
    if !issubset(keys(kwargs), validkwargs)
        throw(ArgumentError("Qgcomp error: unsupported keyword argument in: $(kwargs...)"))
    end
    ################
    # specifying overall effect definition
    ################
    #intvals = :intvals ∈ keys(kwargs) ? kwargs[:intvals] : (1:m.q) .- 1.0
    if :intvals ∈ keys(kwargs)
        m.intvals = kwargs[:intvals]
    end
    #intvals = m.intvals

    ################
    # model form arguments via contrasts
    ################
    if (:contrasts ∈ keys(kwargs)) 
        contrasts = kwargs[:contrasts]
    else
        contrasts = Dict{Symbol,Any}()
    end

    ################
    # underlying model
    ################
    fit_noboot!(m; contrasts=contrasts) # no kwargs... keyword arguments are passed
    m.fitted = false

    if (:B ∈ keys(kwargs)) 
        B = kwargs[:B]
    else
        B = 200
    end

    ################
    # msm 
    ################
    if (:msmformula ∉ keys(kwargs)) && (:degree ∉ keys(kwargs))
        msmformula = m.formula.lhs ~ ConstantTerm(1) + Term(:mixture)
    elseif (:msmformula ∉ keys(kwargs)) && (:degree ∈ keys(kwargs))
        msmformula = m.formula.lhs ~ degreebuilder("mixture", kwargs[:degree])
    elseif (:msmformula ∈ keys(kwargs)) && (:degree ∉ keys(kwargs))
        msmformula = kwargs[:msmformula]
    elseif (:msmformula ∈ keys(kwargs)) && (:degree ∈ keys(kwargs))
        @warn "`msmformula` and `degree` are both specified, but these options both control the same thing. Overriding `degree` and using `msmformula.`"
        msmformula = kwargs[:msmformula]
    end

    if (:msmlink ∈ keys(kwargs)) 
        msmlink = kwargs[:msmlink]
    elseif (:rr ∈ keys(kwargs)) 
        msmlink = kwargs[:rr] ? LogLink() : m.link
    else
        msmlink = m.link
    end
    if (:msmfamily ∈ keys(kwargs)) 
        msmfamily = kwargs[:msmfamily]
    else
        msmfamily = m.family
    end

    # sub-sample or over-sample for msm (or just use sample if mcsize is not specified or equals the sample size)
    uid = unique(m.id)
    mcsize = :mcsize ∈ keys(kwargs) ? kwargs[:mcsize] : length(uid)
    msm, ypred, ypredmean, ypredmsm, meanypredmsm =
        _fit_msm(rng, msmformula, m.data, m.ulfit, msmfamily, msmlink, contrasts, m.expnms, m.intvals, m.id, mcsize; outcomefamily = m.family)
    m.msm = Qgcomp_MSM(msm, coef(msm), ypredmean, ypred, msm.mf.data.mixture, msmfamily, msmlink, contrasts, msmformula)
    m.msm.ypredmsm = ypredmsm
    m.msm.meanypredmsm = meanypredmsm
    ################
    # bootstrapping
    ################
    m.msm.bootparm_draws = Array{Float64,2}(undef, B, length(coef(m.msm.msmfit)))
    m.msm.meanypred_draws = Array{Float64,2}(undef, B, length(ypredmean))
    m.msm.meanypredmsm_draws = Array{Float64,2}(undef, B, length(meanypredmsm))

    for iter = 1:B
        m.msm.bootparm_draws[iter, :], m.msm.meanypred_draws[iter, :], m.msm.meanypredmsm_draws[iter, :] = doboot(
            rng, m.id, m.formula, msmformula, m.data, m.family, m.link, msmfamily, msmlink, m.expnms, m.intvals; contrasts=contrasts,
            kwargs...,
        )
    end
    ################
    # summarizing bootstraps
    ################

    m.msm.bootparm_vcov = cov(m.msm.bootparm_draws)
    m.msm.meanypred_vcov = cov(m.msm.meanypred_draws)
    m.msm.meanypredmsm_vcov = cov(m.msm.meanypredmsm_draws)

    psi, vc_psi = coef(m.msm.msmfit), m.msm.bootparm_vcov
    m.fit = (psi, vc_psi)
    m.fitted = true
end

fit_boot!(m::QGcomp_glm; kwargs...) = fit_boot!(Xoshiro(), m; kwargs...)


#=
using Random, StatsBase, Qgcomp
rng = Xoshiro()
ID = Qgcomp.ID
doboot = Qgcomp.doboot
mcsample = Qgcomp.mcsample
idvals = sort(sample(1:10, 30))

id = ID.(idvals)
id = m.id
=#
function doboot(
    rng,
    id::Vector{ID},
    formula,
    msmformula,
    data,
    family,
    link,
    msmfamily,
    msmlink,
    expnms,
    intvals;
    contrasts::Dict{Symbol,<:Any}=Dict{Symbol,Any}(),
    kwargs...,
)
    uid = unique(id)
    idx = collect(1:length(id))
    #idmap = [idx[findall(values(id) .== vid)] for vid in values(uid)] #observations for each id
    # individual level ids
    selectedids = sort(sample(rng, uid, length(uid), replace = true))

    # rows of data/ids to pull
    bootidmap = [idx[findall(values(id) .== bid)] for bid in values(selectedids)]
    bootidx = reduce(vcat, bootidmap)
    # new individual IDs based on bootstrap copies
    ubootid = ID.(1:length(uid))
    bootid = reduce(vcat, [fill(ubootid[bi], length(bootobs)) for (bi, bootobs) in enumerate(bootidmap)])
    bootdf = data[bootidx, :]
    #bootids = id[bootidx]
    mcsize = :mcsize ∈ keys(kwargs) ? kwargs[:mcsize] : length(uid)
    # underlying fit
    ulfit = fit(GeneralizedLinearModel, formula, bootdf, family, link, contrasts=contrasts) # this form needed for proper use of predict function

    # msmfit
    msm, _, ymeanpred, _, meanypredmsm = _fit_msm(rng, msmformula, bootdf, ulfit, msmfamily, msmlink, contrasts, expnms, intvals, bootid, mcsize; outcomefamily = family)
    # output: parameter draws
    coef(msm), ymeanpred, meanypredmsm
end

# check whether the predictions are constant over covariates (e.g. MSM only includes exposure)
function checkyprevalid(msmformula)
    isvalid = true
    for t in msmformula.rhs
        if hasfield(typeof(t), :sym)
            isvalid = t.sym == :mixture
        elseif hasfield(typeof(t), :args)
            isvalid = t.args[1].sym == :mixture
        end
        !isvalid && break
    end
    isvalid
end


function gen_msmdata(data, idx, intvals, expnms)
    md = [data[idx, :] for _ in intvals]
    for (wq, m) in enumerate(md)
        m[:, expnms] .*= 0.0
        m[:, expnms] .+= intvals[wq]
    end
    reduce(vcat, md)
end


#=
using Qgcomp
using Random, GLM, DataFrames, LSurvival
using Plots

rng = Xoshiro()

#using LinearAlgebra, StatsBase
#loesspred = Qgcomp.loesspred

x1 = rand(100, 3)
x = rand(100, 3)
z = rand(100, 3)
xq, _ = Qgcomp.get_xq(x, 4)
y = randn(100) + xq .*  xq * [0.1, 0.05, 0]
lindata = DataFrame(hcat(y, x, z), [:y, :x1, :x2, :x3, :z1, :z2, :z3])

formula = @formula(y~x1+x1^2+x1*x2+x2+x3+z1+z2+z3 + z2*z3 + z1^2 + z1^3)
msmformula = @formula(y~mixture+mixture^2)
data = lindata
expnms = ["x1", "x2", "x3", "z1"]
q = 10
family  = Normal()
m = Qgcomp.qgcomp_glm_boot(formula, data, expnms, 10, family, msmformula=msmformula)


pointwise = Qgcomp.pointwise
subformula = Qgcomp.subformula
sublhs = Qgcomp.sublhs
gen_msmdata = Qgcomp.gen_msmdata
mcsample = Qgcomp.mcsample


contrasts = m.contrasts
ulfit = m.ulfit
id = m.id
mcsize = 1000
intvals = (1:m.q) .- 1
msmfamily = Normal()
msmlink = IdentityLink()
=#
"""
Fit the MSM to the (predicted or simulated) outcomes in `msmdata.ypred`.

GLM.jl refuses a response outside the support of the family. With a Bernoulli MSM
the response is a predicted probability, not 0/1, so Binomial (same estimating
equations, accepts values in [0, 1]) is used instead. A Poisson MSM needs integer
outcomes, which `_fit_msm` supplies by simulation when the outcome model is Poisson.
"""
function _glm_msm(ff, msmdata, msmfamily, msmlink)
    if msmfamily isa Bernoulli
        return glm(ff, msmdata, Binomial(), msmlink)
    elseif msmfamily isa Poisson && !all(isinteger, msmdata.ypred)
        throw(ArgumentError("A Poisson MSM needs integer outcomes; these are simulated only when the outcome model family is Poisson. Choose another `msmfamily`."))
    end
    glm(ff, msmdata, msmfamily, msmlink)
end


function _fit_msm(rng, msmformula, data, ulfit, msmfamily, msmlink, contrasts, expnms, intvals, id, mcsize; outcomefamily = nothing)
    # modify msm formula to use original exposure
    ff = sublhs(msmformula, :ypred)
    # sampled observations to keep (sub or super-sampling sometimes used for large samples or noisy estimators)
    uid = mcsample(rng, unique(id), mcsize)
    msmidx = reduce(vcat, [findall(values(id) .== sid) for sid in values(uid)])
    # create intervention data for prediction + MSM fitting
    msmdata = gen_msmdata(data, msmidx, intvals, expnms) # expanded dataframe used for predictions from underlying model
    # predict from underlying model in dataset with modified exposures
    pp = GLM.predict(ulfit, msmdata) # prediction from original fit with a dataframe works if the original fit was from a formula
    if outcomefamily isa Poisson
        # simulate counts from the predicted means so the MSM is fit to integer outcomes
        # (Monte Carlo error in the MSM shrinks as `mcsize` grows)
        msmdata.ypred = rand.(rng, Poisson.(pp))
    else
        msmdata.ypred = pp
    end
    # Fit MSM using tacked on exposure
    msmdata.mixture = msmdata[:, expnms[1]]
    msm = _glm_msm(ff, msmdata, msmfamily, msmlink)
    # predict from the MSM
    msmdata.ypredmsm = GLM.predict(msm)
    # predicted means from the outcome model (not the simulated draws) for summaries and plots
    msm, pp, [mean(pp[findall(msmdata.mixture .== iv)]) for iv in intvals], 
    msmdata.ypredmsm, [mean(msmdata.ypredmsm[findall(msmdata.mixture .== iv)]) for iv in intvals]
end


function fit_noboot!(m::QGcomp_glm; kwargs...)
    validkwargs = (:intvals, :breaks, :contrasts)
    if !issubset(keys(kwargs), validkwargs)
        throw(ArgumentError("Qgcomp error: unsupported keyword argument in: $(kwargs...)"))
    end
    ################
    # specifying overall effect definition
    ################
    #intvals = :intvals ∈ keys(kwargs) ? kwargs[:intvals] : (1:m.q) .- 1.0
    if :intvals ∈ keys(kwargs)
        m.intvals = kwargs[:intvals]
    end
    if :breaks ∈ keys(kwargs)
        m.breaks = kwargs[:breaks]
    end

    ################
    # model form arguments via contrasts
    ################
    if :contrasts ∈ keys(kwargs)
        m.contrasts = kwargs[:contrasts]
    else
        m.contrasts = Dict{Symbol,Any}()
    end


    m.ulfit, m.fit = _fit_noboot(m.formula, m.data, m.family, m.link, m.expnms, m.contrasts)
    m.fitted = true
    nothing
end


function _fit_noboot(formula, qdata, family, link, expnms, contrasts)
    ulfit = GLM.fit(GeneralizedLinearModel, formula, qdata, family, link, contrasts=contrasts)
    coefs = coef(ulfit)
    vcnames = String.(coefnames(ulfit))
    vc = vcov(ulfit)
    #psi =  hasintercept(formula) ? psicomb(coefs, vcnames, expnms) : psicomb_noint(coefs, vcnames, expnms)
    #vc_psi = hasintercept(formula) ? vccomb(vc, vcnames, expnms) : vccomb_noint(vc, vcnames, expnms)
    psi =  psicomb(coefs, vcnames, expnms)
    vc_psi = vccomb(vc, vcnames, expnms)
    ulfit, (psi, vc_psi)
end



#=
QGcomp_glm = Qgcomp.QGcomp_glm
fit! = Qgcomp.fit!
=#
"""
```julia
using Qgcomp, DataFrames, StatsModels

x1 = rand(100, 3)
x = rand(100, 3)
z = rand(100, 3)
xq, _ = Qgcomp.get_xq(x, 4)
y = randn(100) + xq * [.1, 0.05, 0]
data = DataFrame(hcat(y,x,z), [:y, :x1, :x2, :x3, :z1, :z2, :z3])
form = @formula(y~x1+x2+x3+z1+z2+z3)
form_noint = @formula(y~-1+x1+x2+x3+z1+z2+z3)
expnms = [:x1, :x2, :x3]

m = qgcomp_glm_noboot(form, data, expnms, 4, Normal())
m = qgcomp_glm_noboot(form_noint, data, expnms, 4, Normal())
fitted(m)
aic(m)
aicc(m)
bic(m)
loglikelihood(m)
```
"""
function qgcomp_glm_noboot(formula, data, expnms, q, family; kwargs...)
    if (:breaks ∈ keys(kwargs)) 
        m = QGcomp_glm(formula, data, expnms, q, family, canonicallink(family), kwargs[:breaks])
    else
        m = QGcomp_glm(formula, data, expnms, q, family)
    end
    fit!(m, bootstrap=false; kwargs...)
    m.qgcweights.isvalid = checklinearadditive(m.formula.rhs, expnms)
    if m.qgcweights.isvalid
        m.qgcweights.neg, m.qgcweights.pos = getweights(coef(m.ulfit), coefnames(m.ulfit), String.(m.expnms))
    end
    m
end


"""
```julia
using Qgcomp, DataFrames, StatsModels, StatsBase

x1 = rand(100, 3)
x = rand(100, 3)
z = rand(100, 3)
xq, _ = Qgcomp.get_xq(x, 4)
y = randn(100) + xq * [.1, 0.05, 0]+ (xq .* xq) * [-.1, 0.05, 0]
ybin = Int.(y .> median(y))
data = DataFrame(hcat(ybin,y,x,z), [:ybin, :y, :x1, :x2, :x3, :z1, :z2, :z3])
form = @formula(y~x1+x2+x3+x1^2+x2^2+x3^2+z1+z2+z3)
formbin = @formula(ybin~x1+x2+x3+x1^2+x2^2+x3^2+z1+z2+z3)
expnms = [:x1, :x2, :x3]

# note the top fit is incorrect
m0 = qgcomp_glm_noboot(form, data, expnms, 4, Normal()) 

# three ways to specify non-linear fits
m = qgcomp_glm_boot(form, data, expnms, 4, Normal(), B=2000, msmformula=@formula(y~mixture+mixture^2)) 
mb = qgcomp_glm_boot(form, data, expnms, 4, Normal(), B=2000, degree=2) 
m2 = qgcomp_glm_ee(form, data, expnms, 4, Normal(), degree=2) 
isfitted(m)
fitted(m)
aic(m)
aicc(m)
bic(m)
loglikelihood(m)

# binary outcome
# note the top fit is incorrect
m0 = qgcomp_glm_noboot(formbin, data, expnms, 4, Bernoulli()) 

# three ways to specify non-linear fits
m = qgcomp_glm_boot(formbin, data, expnms, 4, Binomial(), B=2000, msmformula=@formula(y~mixture+mixture^2)) 
mb = qgcomp_glm_boot(formbin, data, expnms, 4, Binomial(), B=2000, degree=2) 
m2 = qgcomp_glm_ee(formbin, data, expnms2, 4, Binomial(), degree=2) 


```
"""
function qgcomp_glm_boot(rng, formula, data, expnms, q, family; id=nothing, kwargs...)
    if (:breaks ∈ keys(kwargs)) 
        m = QGcomp_glm(formula, data, expnms, q, family, canonicallink(family), kwargs[:breaks])
    else
        m = QGcomp_glm(formula, data, expnms, q, family)
    end
    if isnothing(id)
        m.id = fakeid(data)
    else
        m.id = id
    end
    fit!(rng, m, bootstrap=true; kwargs...)
    m
end


function fakeid(data::D) where{D<:DataFrame}
    ID.(collect(1:size(data, 1)))
end

function fakeid(data::T) where{T<:NamedTuple}
    n = maximum([length(getindex(data, i)) for i in 1:length(data)])
    ID.(collect(1:n))
end



qgcomp_glm_boot(formula, data, expnms, q, family; kwargs...) = qgcomp_glm_boot(Xoshiro(), formula, data, expnms, q, family; kwargs...)


#= #######################################

Re-exports from Base

=# ######################################

function Base.show(io::IO, m::QGcomp_glm)
    if isfitted(m)
        if !isnothing(m.msm)
            println(io, "Underlying fit (Model-based CI)")
            show(io, "text/plain", coeftable(m.ulfit))
            println(io, "\nMSM (Bootstrap based CI)")
        end
        println(io, m.qgcweights)
        show(io, "text/plain", coeftable(m))
    else
        println(io, "Not fitted")
    end
end


Base.show(m::QGcomp_glm) = Base.show(stdout, m)


;