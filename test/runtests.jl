using Test
using Qgcomp
using Random, GLM, DataFrames, LSurvival, StatsBase
#using DataFrames
#using BenchmarkTools # add during testing

expit(mu) = inv(1.0 + exp(-mu))

println("Creating test datasets")
# Linear
rng = Xoshiro(1212)
n = 200
x1 = rand(n, 3)
x = rand(n, 3)
z = rand(n, 3)
xq, _ = Qgcomp.get_xq(x, 4)
y = randn(n) + xq * [0.1, 0.05, 0]
ybin = Int.(expit.(-2.0 .+ xq * [0.1, 0.05, 0]) .> rand(n))
lindata = DataFrame(hcat(y, x, z), [:y, :x1, :x2, :x3, :z1, :z2, :z3])
logitdata = DataFrame(hcat(ybin, x, z), [:y, :x1, :x2, :x3, :z1, :z2, :z3])

# Cox
id, int, out, survdata1 = LSurvival.dgm(MersenneTwister(1212), 100, 20);
d, X = survdata1[:, 4], survdata1[:, 1:3];
wt = ones(length(d)) # random weights just to demonstrate usage
tab = (
    in = int .* 3.1,
    out = out .* 3.1,
    d = d,
    x1 = X[:, 1],
    x2 = rand(rng, size(X, 1)),
    x3 = rand(rng, size(X, 1)),
    z1 = X[:, 2],
    z2 = X[:, 3],
    z3 = rand(rng, size(X, 1)),
);
survdata = DataFrame(tab)


@testset "Continouous outcomes" begin
    form = @formula(y ~ x1 + x2 + x3 + z1 + z2 + z3)
    form_nonlin = @formula(y ~ x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    form_noint = @formula(y ~ -1 + x1 + x2 + x3 + z1 + z2 + z3)
    form_noint_nonlin = @formula(y ~ -1 + x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    expnms = [:x1, :x3]
    mcsize=2000
    newintvals = [0, 2, 4]

    # test 1: does specifying breaks give the same answer as leaving unspecified when the expected answer is the same?
    mint = qgcomp_glm_noboot(form, lindata, expnms, 4, Normal())
    brks = [sort(vcat([-floatmax(), floatmax()], quantile(lindata[:, xnm], [0.25, 0.5, 0.75]))) for xnm in expnms]
    mint_equiv = qgcomp_glm_noboot(form, lindata, expnms, nothing, Normal(), breaks = reduce(hcat, brks))
    @test coef(mint) == coef(mint_equiv)
    @test vcov(mint) == vcov(mint_equiv)

    # test 2: does specifying breaks over-ride q? 
    brks2 = [sort(vcat([-floatmax(), floatmax()], quantile(lindata[:, xnm], [0.2, 0.4, 0.6, 0.8]))) for xnm in expnms] # now quintiles
    mint_nonequiv = qgcomp_glm_noboot(form, lindata, expnms, 4, Normal(), breaks = reduce(hcat, brks2))
    @test coef(mint) != coef(mint_nonequiv)
    # test: do we get the correct number of quantiles even if q disagrees with breaks
    @test sort(unique(mint_nonequiv.data[:, expnms[1]])) == collect(0:4)

    # test 3: does bootstrap point estimate equal the non-bootstrapped point estimate when the MSM is the same as the underlying model?
    mint_boot = qgcomp_glm_boot(form, lindata, expnms, 4, Normal(), msmformula = @formula(y~mixture+x2+z1+z2+z3))
    mint_ee = qgcomp_glm_ee(form, lindata, expnms, 4, Normal(), msmformula = @formula(y~mixture+x2+z1+z2+z3))
    @test isapprox(sort(coef(mint_boot)), sort(coef(mint)), atol = 0.001)
    @test isapprox(sort(coef(mint_ee)), sort(coef(mint)), atol = 0.001)

    # test 1c (ee model): does specifying breaks give the same answer as leaving unspecified when the expected answer is the same?
    mint_equiv_ee = qgcomp_glm_ee( form, lindata, expnms, 4, Normal(), msmformula = @formula(y~mixture+x2+z1+z2+z3), breaks = reduce(hcat, brks), )
    @test isapprox(sort(coef(mint_ee)), sort(coef(mint_equiv_ee)), atol = 0.001)

    # test 4: does underspecifying the intvals give expected results in MSM?
    mint_intvals = qgcomp_glm_noboot(form, lindata, expnms, 4, Normal(), intvals = newintvals)
    mint_intvals_boot = qgcomp_glm_boot( form, lindata, expnms, 4, Normal(), intvals = newintvals, msmformula = @formula(y~mixture+x2+z1+z2+z3) )
    mint_intvals_ee = qgcomp_glm_ee( form, lindata, expnms, 4, Normal(), intvals = newintvals, msmformula = @formula(y~mixture+x2+z1+z2+z3) )
    @test isapprox(sort(coef(mint_intvals)), sort(coef(mint_intvals_boot)), atol = 0.001)
    @test isapprox(sort(coef(mint_intvals)), sort(coef(mint_intvals_ee)), atol = 0.001)
    @test sort(unique(mint_intvals.data[:, expnms[1]])) != newintvals
    @test sort(unique(mint_boot.msm.intvector)) != newintvals
    @test sort(unique(mint_intvals_boot.msm.intvector)) == newintvals
    @test sort(unique(mint_intvals_ee.msm.intvector)) == newintvals

    println("Testing display: linear")
    println(mint_intvals)
    println(mint_intvals_boot)
    println(mint_intvals_ee)

    # test 5: non-linear, quadratic
    # (true quadrtatic term will equal single quadratic term)
    mint_nonlin_boot = qgcomp_glm_boot( form_nonlin, lindata, expnms, 4, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_nonlin_ee = qgcomp_glm_ee( form_nonlin, lindata, expnms, 4, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    @test isapprox(coef(mint_nonlin_boot)[3], coef(mint_nonlin_boot.ulfit)[3], atol = 0.0001) &&
          !isapprox(coef(mint_nonlin_boot)[2], coef(mint_nonlin_boot.ulfit)[2], atol = 0.0001) &&
          isapprox( coef(mint_nonlin_boot)[2], coef(mint_nonlin_boot.ulfit)[2]+coef(mint_nonlin_boot.ulfit)[5], atol = 0.0001, )
    @test isapprox(coef(mint_nonlin_ee)[3], mint_nonlin_ee.ulfit.cols[1][3], atol = 0.0001) &&
          !isapprox(coef(mint_nonlin_ee)[2], mint_nonlin_ee.ulfit.cols[1][2], atol = 0.0001) &&
          isapprox( coef(mint_nonlin_ee)[2], mint_nonlin_ee.ulfit.cols[1][2]+mint_nonlin_ee.ulfit.cols[1][5], atol = 0.0001, )

    println("Testing display: non linear (polynomial)")
    println(mint_nonlin_boot)
    println(mint_nonlin_ee)
      
    # test 5b: non-linear, spline
    knts = rsplineknots(lindata.x1, 5)
    knts2 = rsplineknots(lindata.x2, 5)
    form_spline = term(:y) ~ term(1) + rcs(:x1, knts) + sum([term(Symbol("x$i")) for i in 2:3]) + sum([term(Symbol("z$i")) for i in 1:3])
    form_spline_int = term(:y) ~ term(1) + rcs(:x1, knts)*rcs(:x2, knts2) + sum([term(Symbol("x$i")) for i in 2:3]) + sum([term(Symbol("z$i")) for i in 1:3])

    mint_spline_boot = qgcomp_glm_boot( form_spline, lindata, expnms, nothing, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_spline_ee = qgcomp_glm_ee( form_spline, lindata, expnms, nothing, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_spline_ee2 = qgcomp_glm_ee( form_spline_int, lindata, expnms, nothing, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )

    println("Testing display: non linear (spline)")
    println(mint_spline_boot)
    println(mint_spline_ee)
    println(mint_spline_ee2)

    # test 6: non-linear, interaction
    # note that ordering of terms in underlying fit vary. To fix?
    # (true quadrtatic term will equal single quadratic term), main term will not but will equal sum of terms
    form_nonlinx = @formula(y ~ x1 + x1*x3 + x2 + x3 + z1 + z2 + z3)
    mint_nonlinx_boot = qgcomp_glm_boot( form_nonlinx, lindata, expnms, 4, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_nonlinx_ee = qgcomp_glm_ee( form_nonlinx, lindata, expnms, 4, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    @test isapprox(coef(mint_nonlinx_boot)[3], coef(mint_nonlinx_boot.ulfit)[end], atol = 0.0001) &&
          !isapprox(coef(mint_nonlinx_boot)[2], coef(mint_nonlinx_boot.ulfit)[2], atol = 0.0001) &&
          isapprox( coef(mint_nonlinx_boot)[2], coef(mint_nonlinx_boot.ulfit)[2]+coef(mint_nonlinx_boot.ulfit)[3], atol = 0.0001, )
    @test isapprox(coef(mint_nonlinx_ee)[3], mint_nonlinx_ee.ulfit.cols[1][8], atol = 0.0001) &&
          !isapprox(coef(mint_nonlinx_ee)[2], mint_nonlinx_ee.ulfit.cols[1][2], atol = 0.0001) &&
          isapprox( coef(mint_nonlinx_ee)[2], mint_nonlinx_ee.ulfit.cols[1][2]+mint_nonlinx_ee.ulfit.cols[1][3], atol = 0.0001, )

    # test 7: no intercept
    mnoint = qgcomp_glm_noboot(form_noint, lindata, expnms, 4, Normal())
    @test length(coef(mnoint)) == length(coef(mint)) - 1

    println("Testing display: no intercept")
    println(mnoint)

    # test 8: leaving q=nothing with standardized data
    mint_noq = qgcomp_glm_noboot(form, lindata, expnms, nothing, Normal())
    glm_noq = glm(form, lindata, Normal())
    mint_nonlin_noq = qgcomp_glm_noboot(form_nonlin, lindata, expnms, nothing, Normal())
    glm_nonlin_noq = glm(form_nonlin, lindata, Normal())
    @test coef(mint_noq.ulfit) == coef(glm_noq)
    @test coef(mint_nonlin_noq.ulfit) == coef(glm_nonlin_noq)
end



@testset "Survival outcomes" begin

    form = @formula(Surv(in, out, d) ~ x1 + x2 + x3 + z1 + z2 + z3)
    form_nole = @formula(Surv(out, d) ~ x1 + x2 + x3 + z1 + z2 + z3)
    form_nonlin = @formula(Surv(in, out, d) ~ x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    form_noint = @formula(Surv(in, out, d) ~ -1 + x1 + x2 + x3 + z1 + z2 + z3)
    form_noint_nonlin = @formula(Surv(in, out, d) ~ -1 + x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    form_simple = @formula(Surv(in, out, d) ~ x1 + x2)
    expnms = [:x1, :x3]
    mcsize = 2000

    # test 1: does specifying breaks give the same answer as leaving unspecified when the expected answer is the same?
    mint = qgcomp_cox_noboot(form, survdata, expnms, 4)
    brks = [sort(vcat([-floatmax(), floatmax()], quantile(survdata[:, xnm], [0.25, 0.5, 0.75]))) for xnm in expnms]
    mint_equiv = qgcomp_cox_noboot(form, survdata, expnms, nothing, breaks = reduce(hcat, brks))
    @test coef(mint) == coef(mint_equiv)
    @test vcov(mint) == vcov(mint_equiv)

    println("Testing display: Cox model")
    println(mint)

    # test 2: does specifying breaks over-ride q? 
    brks2 = [sort(vcat([-floatmax(), floatmax()], quantile(survdata[:, xnm], [0.2, 0.4, 0.6, 0.8]))) for xnm in expnms] # now quintiles
    mint_nonequiv = qgcomp_cox_noboot(form, survdata, expnms, 4, breaks = reduce(hcat, brks2))
    @test coef(mint) != coef(mint_nonequiv)
    # test: do we get the correct number of quantiles even if q disagrees with breaks
    @test sort(unique(mint_nonequiv.data[:, expnms[1]])) == collect(0:4)

    # test 3: does bootstrap point estimate equal the non-bootstrapped point estimate when the MSM is the same as the underlying model?
    mint_nole = qgcomp_cox_noboot(form_nole, survdata, expnms, 3)
    mint_nole_boot = qgcomp_cox_boot( Xoshiro(1232), form_nole, survdata, expnms, 3, msmformula = @formula(Surv(out, d)~mixture+x2+z1+z2+z3), B = 1, mcsize = 20000)
    @test isapprox(sort(coef(mint_nole)), sort(coef(mint_nole_boot)), atol = 0.05)

    # test 4: does underspecifying the intvals give expected results in MSM?
    newintvals = [0.0, 2.0, 4.0]
    mint_intvals = qgcomp_cox_noboot(form_nole, survdata, expnms, 4, intvals = newintvals)
    mint_intvals_boot = qgcomp_cox_boot( form_nole, survdata, expnms, 4, intvals = newintvals, msmformula = @formula(Surv(out, d)~mixture+x2+z1+z2+z3), B = 2, mcsize = 20000, )
    @test isapprox(sort(coef(mint_intvals)), sort(coef(mint_intvals_boot)), atol = 0.05)
    @test sort(unique(mint_intvals.data[:, expnms[1]])) != newintvals
    @test sort(unique(mint_nole_boot.msm.intvector)) != newintvals
    @test sort(unique(mint_intvals_boot.msm.intvector)) == newintvals

    println("Testing display: Cox model")
    println(mint_intvals_boot)

    # test 5: non-linear, quadratic
    # (true quadrtatic term will equal single quadratic term)
    # very time intensive, skipped

    # test 5b: non-linear, spline
    knts = rsplineknots(survdata.x1, 5)
    knts2 = rsplineknots(survdata.x2, 5)
    ff = @formula(Surv(out, d)~1)
    form_spline = ff.lhs ~ rcs(:x1, knts) + sum([term(Symbol("x$i")) for i in 2:3]) + sum([term(Symbol("z$i")) for i in 1:3])
    newintvals = [0.0, 2.0, 4.0]
    mint_spline = qgcomp_cox_boot(form_spline, survdata, expnms, nothing, intvals = newintvals, msmformula=@formula(Surv(out, d)~mixture + mixture^2))
    println("Testing display: Cox model with spline")
    println(mint_spline)

    # test 6: non-linear, interaction
    # (true quadrtatic term will equal single quadratic term), main term will not but will equal sum of terms
    # very time intensive, skipped

    # test 7: no intercept (just check for error here - no longer an error!)
    
    #=
    msg = try
        qgcomp_cox_noboot(form_noint, survdata, expnms, 4)
    catch e
        e
    end
    @test typeof(msg) == MethodError
    =#
    
    # test 8: leaving q=nothing with standardized data
    mint_noq = qgcomp_cox_noboot(form, survdata, expnms, nothing)
    coxph_noq = coxph(form, survdata)
    mint_nonlin_noq = qgcomp_cox_noboot(form_nonlin, survdata, expnms, nothing)
    coxph_nonlin_noq = coxph(form_nonlin, survdata)
    @test coef(mint_noq.ulfit) == coef(coxph_noq)
    @test sort(coef(mint_nonlin_noq.ulfit)) == sort(coef(coxph_nonlin_noq))

    # test 5: does bootstrapping appropriately catch issues with late entry
    #mcoxul = coxph(@formula(Surv(in, out, d)~x+z1+z2), tab, ties = "efron", wts = wt)
    mcox = qgcomp_cox_noboot(form, survdata, expnms, 4)
    e = try
        qgcomp_cox_boot(form, survdata, expnms, 4, mcsize = 2000)
    catch e
        e
    end
    @test typeof(e)<:AssertionError
end


@testset "Binary outcomes" begin
    form = @formula(y ~ x1 + x2 + x3 + z1 + z2 + z3)
    form_nonlin = @formula(y ~ x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    form_noint = @formula(y ~ -1 + x1 + x2 + x3 + z1 + z2 + z3)
    form_noint_nonlin = @formula(y ~ -1 + x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    expnms = [:x1, :x3]
    mcsize=2000

    # test 1: does specifying breaks give the same answer as leaving unspecified when the expected answer is the same?
    mint = qgcomp_glm_noboot(form, logitdata, expnms, 4, Binomial())
    brks = [sort(vcat([-floatmax(), floatmax()], quantile(logitdata[:, xnm], [0.25, 0.5, 0.75]))) for xnm in expnms]
    mint_equiv = qgcomp_glm_noboot(form, logitdata, expnms, nothing, Binomial(), breaks = reduce(hcat, brks))
    @test coef(mint) == coef(mint_equiv)
    @test vcov(mint) == vcov(mint_equiv)

    # test 2: does specifying breaks over-ride q? 
    brks2 = [sort(vcat([-floatmax(), floatmax()], quantile(logitdata[:, xnm], [0.2, 0.4, 0.6, 0.8]))) for xnm in expnms] # now quintiles
    mint_nonequiv = qgcomp_glm_noboot(form, logitdata, expnms, 4, Binomial(), breaks = reduce(hcat, brks2))
    @test coef(mint) != coef(mint_nonequiv)
    # test: do we get the correct number of quantiles even if q disagrees with breaks
    @test sort(unique(mint_nonequiv.data[:, expnms[1]])) == collect(0:4)

    # test 3: does bootstrap point estimate equal the non-bootstrapped point estimate when the MSM is the same as the underlying model?
    mint_boot = qgcomp_glm_boot(form, logitdata, expnms, 4, Binomial(), msmformula = @formula(y~mixture+x2+z1+z2+z3))
    mint_ee = qgcomp_glm_ee(form, logitdata, expnms, 4, Binomial(), msmformula = @formula(y~mixture+x2+z1+z2+z3))
    @test isapprox(sort(coef(mint_boot)), sort(coef(mint)), atol = 0.001)
    @test isapprox(sort(coef(mint_ee)), sort(coef(mint)), atol = 0.001)

    # test 1c (ee model): does specifying breaks give the same answer as leaving unspecified when the expected answer is the same?
    mint_equiv_ee = qgcomp_glm_ee(
        form,
        logitdata,
        expnms,
        4,
        Binomial(),
        msmformula = @formula(y~mixture+x2+z1+z2+z3),
        breaks = reduce(hcat, brks),
    )
    @test isapprox(sort(coef(mint_ee)), sort(coef(mint_equiv_ee)), atol = 0.001)

    # test 4: does underspecifying the intvals give expected results in MSM?
    newintvals = [0, 2, 4]
    mint_intvals = qgcomp_glm_noboot(form, logitdata, expnms, 4, Binomial(), intvals = newintvals)
    mint_intvals_boot = qgcomp_glm_boot( form, logitdata, expnms, 4, Binomial(), intvals = newintvals, msmformula = @formula(y~mixture+x2+z1+z2+z3) )
    mint_intvals_ee = qgcomp_glm_ee( form, logitdata, expnms, 4, Binomial(), intvals = newintvals, msmformula = @formula(y~mixture+x2+z1+z2+z3) )
    @test isapprox(sort(coef(mint_intvals)), sort(coef(mint_intvals_boot)), atol = 0.001)
    @test isapprox(sort(coef(mint_intvals)), sort(coef(mint_intvals_ee)), atol = 0.001)
    @test sort(unique(mint_intvals.data[:, expnms[1]])) != newintvals
    @test sort(unique(mint_boot.msm.intvector)) != newintvals
    @test sort(unique(mint_intvals_boot.msm.intvector)) == newintvals
    @test sort(unique(mint_intvals_ee.msm.intvector)) == newintvals

    # test 5: non-linear, quadratic
    # (true quadrtatic term will equal single quadratic term)
    mint_nonlin_boot = qgcomp_glm_boot( form_nonlin, logitdata, expnms, 4, Binomial(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_nonlin_ee = qgcomp_glm_ee( form_nonlin, logitdata, expnms, 4, Binomial(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    @test isapprox(coef(mint_nonlin_boot)[3], coef(mint_nonlin_boot.ulfit)[3], atol = 0.0001) &&
          !isapprox(coef(mint_nonlin_boot)[2], coef(mint_nonlin_boot.ulfit)[2], atol = 0.0001) &&
          isapprox( coef(mint_nonlin_boot)[2], coef(mint_nonlin_boot.ulfit)[2]+coef(mint_nonlin_boot.ulfit)[5], atol = 0.0001, )
    @test isapprox(coef(mint_nonlin_ee)[3], mint_nonlin_ee.ulfit.cols[1][3], atol = 0.0001) &&
          !isapprox(coef(mint_nonlin_ee)[2], mint_nonlin_ee.ulfit.cols[1][2], atol = 0.0001) &&
          isapprox( coef(mint_nonlin_ee)[2], mint_nonlin_ee.ulfit.cols[1][2]+mint_nonlin_ee.ulfit.cols[1][5], atol = 0.0001, )

    # test 5b: non-linear, spline
    knts = rsplineknots(logitdata.x1, 5)
    knts2 = rsplineknots(logitdata.x2, 5)
    form_spline = term(:y) ~ term(1) + rcs(:x1, knts) + sum([term(Symbol("x$i")) for i in 2:3]) + sum([term(Symbol("z$i")) for i in 1:3])
    form_spline_int = term(:y) ~ term(1) + rcs(:x1, knts)*rcs(:x2, knts2) + sum([term(Symbol("x$i")) for i in 2:3]) + sum([term(Symbol("z$i")) for i in 1:3])

    mint_spline_boot = qgcomp_glm_boot( form_spline, logitdata, expnms, nothing, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_spline_ee = qgcomp_glm_ee( form_spline, logitdata, expnms, nothing, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_spline_ee2 = qgcomp_glm_ee( form_spline_int, logitdata, expnms, nothing, Normal(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )

    println("Testing display: non linear (spline, logistic)")
    println(mint_spline_boot)
    println(mint_spline_ee)
    println(mint_spline_ee2)

    # test 6: non-linear, interaction
    # (true quadrtatic term will equal single quadratic term), main term will not but will equal sum of terms
    form_nonlinx = @formula(y ~ x1 + x1*x3 + x2 + x3 + z1 + z2 + z3)
    mint_nonlinx_boot = qgcomp_glm_boot( form_nonlinx, logitdata, expnms, 4, Binomial(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    mint_nonlinx_ee = qgcomp_glm_ee( form_nonlinx, logitdata, expnms, 4, Binomial(), intvals = newintvals, msmformula = @formula(y~mixture + mixture^2 + x2 + z1 + z2 + z3) )
    @test isapprox(coef(mint_nonlinx_boot)[3], coef(mint_nonlinx_boot.ulfit)[end], atol = 0.0001) &&
          !isapprox(coef(mint_nonlinx_boot)[2], coef(mint_nonlinx_boot.ulfit)[2], atol = 0.0001) &&
          isapprox( coef(mint_nonlinx_boot)[2], coef(mint_nonlinx_boot.ulfit)[2]+coef(mint_nonlinx_boot.ulfit)[3], atol = 0.0001, )
    @test isapprox(coef(mint_nonlinx_ee)[3], mint_nonlinx_ee.ulfit.cols[1][8], atol = 0.0001) &&
          !isapprox(coef(mint_nonlinx_ee)[2], mint_nonlinx_ee.ulfit.cols[1][2], atol = 0.0001) &&
          isapprox( coef(mint_nonlinx_ee)[2], mint_nonlinx_ee.ulfit.cols[1][2]+mint_nonlinx_ee.ulfit.cols[1][3], atol = 0.0001, )

    # test 7: no intercept
    mnoint = qgcomp_glm_noboot(form_noint, logitdata, expnms, 4, Binomial())
    @test length(coef(mnoint)) == length(coef(mint)) - 1

    # test 8: leaving q=nothing with standardized data
    mint_noq = qgcomp_glm_noboot(form, logitdata, expnms, nothing, Binomial())
    glm_noq = glm(form, logitdata, Binomial())
    mint_nonlin_noq = qgcomp_glm_noboot(form_nonlin, logitdata, expnms, nothing, Binomial())
    glm_nonlin_noq = glm(form_nonlin, logitdata, Binomial())
    @test coef(mint_noq.ulfit) == coef(glm_noq)
    @test coef(mint_nonlin_noq.ulfit) == coef(glm_nonlin_noq)

    # misc uncategorized function calls

    # these are expected to converge to zero in large samples
    #=
    logit_mnointnolin = qgcomp_glm_boot(form_noint_nonlin, logitdata, expnms, 4, Binomial())
    logitlog_mnointnolin = qgcomp_glm_boot(form_noint_nonlin, logitdata, expnms, 4, Binomial(), msmlink = LogLink())
    #logitlog_mnointnolin_alt =  qgcomp_glm_boot(form_noint_nonlin, logitdata, expnms, 4, Binomial(), rr=true)
    logitident_mnointnolin = qgcomp_glm_boot( form_noint_nonlin, logitdata, expnms, 4, Binomial(), msmfamily = Normal(), msmlink = IdentityLink(), )
    logit_mnointnolin = qgcomp_glm_boot(form_noint_nonlin, logitdata, expnms, 4, Binomial(), degree = 2)
    logit_mnointnolin2 = qgcomp_glm_boot( form_noint_nonlin, logitdata, expnms, 4, Binomial(), msmformula = @formula(y~-1 + mixture + mixture^2 + x2 + z1 + z2 + z3) )

    # misc 
    logit_mnoint = qgcomp_glm_noboot(form_noint, logitdata, expnms, 4, Bernoulli())
    =#
end



@testset "Count outcomes" begin
    form = @formula(y ~ x1 + x2 + x3 + z1 + z2 + z3)
    form_nonlin = @formula(y ~ x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    form_noint = @formula(y ~ -1 + x1 + x2 + x3 + z1 + z2 + z3)
    form_noint_nonlin = @formula(y ~ -1 + x1 + x1^2 + x2 + x3 + z1 + z2 + z3)
    expnms = [:x1, :x3]
    mcsize=2000

end



using Random, DataFrames, GLM, LSurvival, StatsBase, LinearAlgebra
using Distributions: Chisq

const XNM = [:x1, :x2, :x3]
const XSTR = String.(XNM)

se(m) = sqrt.(diag(vcov(m)))
logistic(x) = 1 / (1 + exp(-x))

# oracle: quantize the exposures outside of the fitting functions
function quantized(dat, q = 4)
    qd = copy(dat)
    for x in XNM
        qd[!, x] = Qgcomp.quantize(dat[!, x], q)[1]
    end
    qd
end

# oracle: sum of exposure coefficients and its delta-method standard error
function psi_oracle(fitobj)
    w = Float64.(in.(String.(coefnames(fitobj)), Ref(XSTR)))
    dot(w, coef(fitobj)), sqrt(dot(w, vcov(fitobj) * w))
end

function simdata(rng, n)
    dat = DataFrame(x1 = rand(rng, n), x2 = rand(rng, n), x3 = rand(rng, n),
                    z1 = rand(rng, n), z2 = rand(rng, n))
    qd = quantized(dat)
    lp = 0.20 .* qd.x1 .+ 0.10 .* qd.x2 .- 0.05 .* qd.x3 .+ 0.3 .* dat.z1
    dat.y = lp .+ randn(rng, n)
    dat.ybin = Int.(rand(rng, n) .< logistic.(-1.5 .+ lp))
    dat.ylow = Int.(rand(rng, n) .< exp.(-1.8 .+ 0.15 .* qd.x1 .+ 0.10 .* qd.x2 .+ 0.3 .* dat.z1 .- 0.3))
    # Poisson counts by inversion
    dat.ycount = [begin
        mu = exp(-0.5 + l); u = rand(rng); k = 0; p = exp(-mu); c = p
        while u > c
            k += 1; p *= mu / k; c += p
        end
        k
    end for l in lp]
    t = randexp(rng, n) ./ exp.(lp .- 0.5)
    cens = 2.0 .* rand(rng, n) .+ 0.2
    dat.t = min.(t, cens)
    dat.d = Int.(t .<= cens)
    dat
end

const DAT = simdata(Xoshiro(20261229), 400)

@testset "Qgcomp: R-style module tests" begin

@testset "quantize" begin
    xq, br = Qgcomp.quantize(DAT.x1, 4)
    @test sort(unique(xq)) == 0:3
    @test all(==(100), values(countmap(xq)))
    @test length(br) == 5
    @test br[1] == -floatmax() && br[end] == floatmax()
    @test br[2:4] == quantile(DAT.x1, [0.25, 0.5, 0.75])
    # re-using breaks reproduces the scores; out-of-range values go to end bins
    @test Qgcomp.quantize(DAT.x1; breaks = br)[1] == xq
    @test Qgcomp.quantize([-1e10, 1e10]; breaks = br)[1] == [0, 3]
    # intervals are right-closed, as with R's cut()
    @test Qgcomp.quantize([1.0, 2.0, 3.0]; breaks = [-Inf, 1.0, 2.0, Inf])[1] == [0, 1, 2]
end

@testset "input data are not modified" begin
    before = copy(DAT)
    qgcomp_glm_noboot(@formula(y ~ x1 + x2 + x3), DAT, XNM, 4, Normal())
    qgcomp_glm_boot(Xoshiro(1), @formula(y ~ x1 + x2 + x3), DAT, XNM, 4, Normal(); B = 3)
    qgcomp_glm_ee(@formula(y ~ x1 + x2 + x3), DAT, XNM, 4, Normal())
    @test DAT == before
end

@testset "noboot equals GLM on quantized data: $lab" for (lab, resp, fam) in (
        ("gaussian", :y, Normal()), ("binomial", :ybin, Binomial()), ("poisson", :ycount, Poisson()))
    form = term(resp) ~ sum(term.((:x1, :x2, :x3, :z1, :z2)))
    m = qgcomp_glm_noboot(form, DAT, XNM, 4, fam)
    g = glm(form, quantized(DAT), fam)
    psi, sepsi = psi_oracle(g)
    @test coef(m.ulfit) ≈ coef(g)
    @test coef(m)[1] ≈ coef(g)[1]
    @test coef(m)[2] ≈ psi
    @test se(m)[2] ≈ sepsi
    @test coef(m)[3:4] ≈ coef(g)[5:6]
    @test vcov(m) ≈ vcov(m)'
    ct = coeftable(m)
    @test ct.rownms == ["(Intercept)", "mixture", "z1", "z2"]
end

@testset "covariate listed before exposures" begin
    form = @formula(y ~ z1 + z2 + x1 + x2 + x3)
    m = qgcomp_glm_noboot(form, DAT, XNM, 4, Normal())
    g = glm(form, quantized(DAT), Normal())
    psi, sepsi = psi_oracle(g)
    @test coef(m)[2] ≈ psi
    @test se(m)[2] ≈ sepsi                   # SE must belong to the same term as coef
    @test se(m)[3] ≈ stderror(g)[2]          # z1
end

@testset "covariate listed before exposures, Cox" begin
    form = @formula(Surv(t, d) ~ z1 + x1 + x2 + x3)
    m = qgcomp_cox_noboot(form, DAT, XNM, 4)
    psi, sepsi = psi_oracle(coxph(form, quantized(DAT)))
    @test coef(m)[1] ≈ psi
    @test se(m)[1] ≈ sepsi
end

@testset "weights" begin
    m = qgcomp_glm_noboot(@formula(y ~ x1 + x2 + x3 + z1), DAT, XNM, 4, Normal())
    w = m.qgcweights
    @test Qgcomp.isvalid(w)
    for part in (w.pos, w.neg)
        nrow(part) == 0 && continue
        @test sum(part.weight) ≈ 1
        @test all(0 .<= part.weight .<= 1)
        @test sum(part.coef) ≈ part.ψ_partial[1]
    end
    @test sort(vcat(w.pos.exposure, w.neg.exposure)) == XSTR
    @test sum(w.pos.coef) + sum(w.neg.coef) ≈ coef(m)[2]
    @test all(w.pos.coef .>= 0) && all(w.neg.coef .< 0)
    # weights are not defined for non-linear / non-additive exposure models
    @test !Qgcomp.isvalid(qgcomp_glm_noboot(@formula(y ~ x1 + x1^2 + x2 + x3), DAT, XNM, 4, Normal()).qgcweights)
    @test !Qgcomp.isvalid(qgcomp_glm_noboot(@formula(y ~ x1 * x2 + x3), DAT, XNM, 4, Normal()).qgcweights)
end

@testset "exposure names and ordering" begin
    form = @formula(y ~ x1 + x2 + x3 + z1)
    a = qgcomp_glm_noboot(form, DAT, XNM, 4, Normal())
    b = qgcomp_glm_noboot(form, DAT, XSTR, 4, Normal())
    c = qgcomp_glm_noboot(form, DAT, reverse(XNM), 4, Normal())
    @test coef(a) == coef(b) == coef(c)
    @test vcov(a) == vcov(b) == vcov(c)
end

@testset "q = nothing leaves exposures as supplied" begin
    qd = quantized(DAT)
    form = @formula(y ~ x1 + x2 + x3 + z1)
    a = qgcomp_glm_noboot(form, qd, XNM, nothing, Normal())
    b = qgcomp_glm_noboot(form, DAT, XNM, 4, Normal())
    @test coef(a) ≈ coef(b)
    @test vcov(a) ≈ vcov(b)
end

@testset "categorical covariate" begin
    dat = copy(DAT)
    dat.g = rand(Xoshiro(3), ["a", "b", "c"], nrow(dat))
    form = @formula(y ~ x1 + x2 + x3 + g)
    m = qgcomp_glm_noboot(form, dat, XNM, 4, Normal())
    psi, sepsi = psi_oracle(glm(form, quantized(dat), Normal()))
    @test coef(m)[2] ≈ psi
    @test se(m)[2] ≈ sepsi
    @test length(coef(m)) == 4
    @test coeftable(m).rownms == ["(Intercept)", "mixture", "g: b", "g: c"]
end

@testset "parameter recovery in a large sample" begin
    big = simdata(Xoshiro(99), 20_000)
    m = qgcomp_glm_noboot(@formula(y ~ x1 + x2 + x3 + z1), big, XNM, 4, Normal())
    @test isapprox(coef(m)[2], 0.25; atol = 0.03)
end

@testset "boot: seeds and standard errors" begin
    form = @formula(y ~ x1 + x2 + x3 + z1)
    a = qgcomp_glm_boot(Xoshiro(42), form, DAT, XNM, 4, Normal(); B = 25)
    b = qgcomp_glm_boot(Xoshiro(42), form, DAT, XNM, 4, Normal(); B = 25)
    c = qgcomp_glm_boot(Xoshiro(43), form, DAT, XNM, 4, Normal(); B = 25)
    @test coef(a) == coef(b) && vcov(a) == vcov(b)
    @test coef(a) ≈ coef(c)                    # point estimate is not random here
    @test vcov(a) != vcov(c)
    @test size(a.msm.bootparm_draws) == (25, 2)
    big = qgcomp_glm_boot(Xoshiro(44), form, DAT, XNM, 4, Normal(); B = 500)
    nb = qgcomp_glm_noboot(form, DAT, XNM, 4, Normal())
    @test isapprox(se(big)[2], se(nb)[2]; rtol = 0.2)
end

@testset "boot: clustered resampling" begin
    base = simdata(Xoshiro(5), 100)
    dat = base[repeat(1:100, inner = 4), :]     # 4 identical rows per person
    ids = Qgcomp.ID.(repeat(1:100, inner = 4))
    form = @formula(y ~ x1 + x2 + x3 + z1)
    naive = qgcomp_glm_boot(Xoshiro(6), form, dat, XNM, 4, Normal(); B = 200)
    clus = qgcomp_glm_boot(Xoshiro(6), form, dat, XNM, 4, Normal(); B = 200, id = ids)
    @test coef(clus) ≈ coef(naive)
    @test se(clus)[2] > 1.5 * se(naive)[2]      # theory: about 2x
end

@testset "degree is shorthand for a polynomial msmformula" begin
    form = @formula(y ~ x1 + x1^2 + x2 + x3 + z1)
    msm = @formula(y ~ mixture + mixture^2)
    a = qgcomp_glm_boot(Xoshiro(7), form, DAT, XNM, 4, Normal(); B = 5, degree = 2)
    b = qgcomp_glm_boot(Xoshiro(7), form, DAT, XNM, 4, Normal(); B = 5, msmformula = msm)
    @test coef(a) ≈ coef(b) && vcov(a) ≈ vcov(b)
    c = qgcomp_glm_ee(form, DAT, XNM, 4, Normal(); degree = 2)
    @test isapprox(coef(c), coef(b); atol = 1e-5)
end

@testset "estimating equations: linear model" begin
    form = @formula(y ~ x1 + x2 + x3 + z1)
    m = qgcomp_glm_ee(form, DAT, XNM, 4, Normal())
    nb = qgcomp_glm_noboot(form, DAT, XNM, 4, Normal())
    @test isapprox(coef(m), coef(nb)[1:2] .+ [coef(nb)[3] * mean(DAT.z1), 0.0]; atol = 1e-5)
    @test isapprox(se(m)[2], se(nb)[2]; rtol = 0.2)   # sandwich vs model-based
    @test issymmetric(round.(vcov(m), digits = 10))
end

@testset "count outcomes: log-linear MSM reproduces conditional psi" begin
    form = @formula(ycount ~ x1 + x2 + x3 + z1)
    nb = qgcomp_glm_noboot(form, DAT, XNM, 4, Poisson())
    # the MSM is fit to simulated counts: Monte Carlo SD of psi is about 0.003 with mcsize = 20_000
    bt = qgcomp_glm_boot(Xoshiro(8), form, DAT, XNM, 4, Poisson(); B = 5, mcsize = 20_000)
    ee = qgcomp_glm_ee(form, DAT, XNM, 4, Poisson())
    @test isapprox(coef(bt)[2], coef(nb)[2]; atol = 0.02)
    @test isapprox(coef(ee)[2], coef(nb)[2]; atol = 1e-4)
end

@testset "binary outcomes: marginal OR and RR, boot vs ee" begin
    form = @formula(ylow ~ x1 + x2 + x3 + z1)
    for rr in (false, true)
        bt = qgcomp_glm_boot(Xoshiro(9), form, DAT, XNM, 4, Binomial(); B = 5, rr = rr)
        ee = qgcomp_glm_ee(form, DAT, XNM, 4, Binomial(); rr = rr)
        @test isapprox(coef(bt), coef(ee); atol = 1e-3)
        @test bt.msm.msmlink == (rr ? LogLink() : LogitLink())
    end
end

@testset "Bernoulli() works with ee, as it does with noboot" begin
    form = @formula(ybin ~ x1 + x2 + x3)
    a = qgcomp_glm_ee(form, DAT, XNM, 4, Bernoulli())
    b = qgcomp_glm_ee(form, DAT, XNM, 4, Binomial())
    @test coef(a) ≈ coef(b)
end

@testset "all estimators store the same breaks" begin
    form = @formula(y ~ x1 + x2 + x3)
    nb = qgcomp_glm_noboot(form, DAT, XNM, 4, Normal())
    bt = qgcomp_glm_boot(Xoshiro(10), form, DAT, XNM, 4, Normal(); B = 3)
    ee = qgcomp_glm_ee(form, DAT, XNM, 4, Normal())
    @test bt.breaks == nb.breaks
    @test ee.breaks == nb.breaks
end

@testset "pointwise bounds, noboot (internal function)" begin
    m = qgcomp_glm_noboot(@formula(y ~ x1 + x2 + x3 + z1), DAT, XNM, 4, Normal())
    b = Qgcomp.pointwise_bounds(m, [0, 1, 2, 3], 1)   # mixture, linpred, diff, ll, ul, se
    @test b[:, 1] == [0, 1, 2, 3]
    @test b[:, 3] ≈ coef(m)[2] .* (b[:, 1] .- 1)
    @test b[:, 6] ≈ se(m)[2] .* abs.(b[:, 1] .- 1)
    @test b[:, 5] .- b[:, 3] ≈ 1.959964 .* b[:, 6] atol = 1e-5
end

@testset "bounds, boot and ee: $lab" for (lab, fitter) in (
        ("boot", f -> qgcomp_glm_boot(Xoshiro(11), f, DAT, XNM, 4, Normal(); B = 100)),
        ("ee", f -> qgcomp_glm_ee(f, DAT, XNM, 4, Normal())))
    m = fitter(@formula(y ~ x1 + x2 + x3 + z1))
    b = bounds(m)
    pw = b[:pointwise]
    @test pw.mixture == [0, 1, 2, 3]
    @test pw.diff ≈ coef(m)[2] .* pw.mixture
    @test pw.se_diff ≈ se(m)[2] .* pw.mixture
    @test all(pw.ll_diff .<= pw.diff .<= pw.ul_diff)
    @test all(b[:model].ll_simul .<= b[:model].linpred .<= b[:model].ul_simul)
    @test occursin("Pointwise bounds", sprint(printbounds, b))
end

@testset "simultaneous band comes from draws inside the confidence set" begin
    m = qgcomp_glm_ee(@formula(y ~ x1 + x2 + x3 + z1), DAT, XNM, 4, Normal())
    b = bounds(m)[:model]
    D = [ones(4) b.mixture]
    limit = sqrt(quantile(Chisq(2), 0.95)) .* sqrt.(diag(D * vcov(m) * D'))
    @test all(b.ul_simul .- b.linpred .<= 1.02 .* limit)
    @test all(b.linpred .- b.ll_simul .<= 1.02 .* limit)
end

@testset "bounds() on a noboot fit" begin
    m = qgcomp_glm_noboot(@formula(y ~ x1 + x2 + x3), DAT, XNM, 4, Normal())
    @test nrow(bounds(m)[:pointwise]) == 4
end

@testset "noboot model-wise band varies with the mixture" begin
    m = qgcomp_glm_noboot(@formula(y ~ x1 + x2 + x3), DAT, XNM, 4, Normal())
    b = Qgcomp.modelwise_bounds(m, [0, 1, 2, 3], 0)   # mixture, linpred, ll, ul
    @test b[4, 3] > b[1, 3]
    @test all(b[:, 3] .<= b[:, 2] .<= b[:, 4])
end

@testset "bounds at non-integer mixture values" begin
    m = qgcomp_glm_ee(@formula(y ~ x1 + x2 + x3), DAT, XNM, 4, Normal())
    b = bounds(m, [0.0, 0.5, 1.0])
    @test b[:pointwise].diff ≈ coef(m)[2] .* [0.0, 0.5, 1.0]
end

@testset "Cox: noboot equals coxph on quantized data" begin
    form = @formula(Surv(t, d) ~ x1 + x2 + x3 + z1)
    m = qgcomp_cox_noboot(form, DAT, XNM, 4)
    g = coxph(form, quantized(DAT))
    psi, sepsi = psi_oracle(g)
    @test coef(m.ulfit) ≈ coef(g)
    @test coef(m)[1] ≈ psi
    @test se(m)[1] ≈ sepsi
    @test coeftable(m).rownms == ["mixture", "z1"]
    @test sum(m.qgcweights.pos.coef) + sum(m.qgcweights.neg.coef) ≈ psi
end

@testset "Cox: boot with default MSM is reproducible" begin
    form = @formula(Surv(t, d) ~ x1 + x2 + x3 + z1)
    a = qgcomp_cox_boot(Xoshiro(12), form, DAT, XNM, 4; B = 5, mcsize = 1000)
    b = qgcomp_cox_boot(Xoshiro(12), form, DAT, XNM, 4; B = 5, mcsize = 1000)
    @test coef(a) == coef(b) && vcov(a) == vcov(b)
    @test length(coef(a)) == 1
    @test size(a.msm.bootparm_draws) == (5, 1)
end

@testset "Cox boot accepts id" begin
    ids = Qgcomp.ID.(collect(1:nrow(DAT)))
    m = qgcomp_cox_boot(Xoshiro(13), @formula(Surv(t, d) ~ x1 + x2 + x3), DAT, XNM, 4;
                        B = 2, mcsize = 500, id = ids)
    @test Qgcomp.isfitted(m)
end

@testset "Cox: simulated risk matches observed risk" begin
    # null exposure effect, uncommon outcome, administrative censoring at time 1
    rng = Xoshiro(21)
    n = 2000
    dat = DataFrame(x1 = rand(rng, n), x2 = rand(rng, n), x3 = rand(rng, n))
    tt = randexp(rng, n) ./ 0.1
    dat.t = min.(tt, 1.0)
    dat.d = Int.(tt .<= 1.0)
    m = qgcomp_cox_boot(Xoshiro(22), @formula(Surv(t, d) ~ x1 + x2 + x3), dat, XNM, 4; B = 2)
    @test all(abs.(m.msm.meanypred .- mean(dat.d)) .< 0.04)
end

@testset "Cox boot accepts breaks" begin
    br = reduce(hcat, [Qgcomp.getbreaks(DAT[!, x], 4) for x in XNM])
    m = qgcomp_cox_boot(Xoshiro(23), @formula(Surv(t, d) ~ x1 + x2 + x3), DAT, XNM, nothing;
                        B = 2, mcsize = 500, breaks = br)
    @test Qgcomp.isfitted(m)
end

@testset "ee accepts link" begin
    form = @formula(ybin ~ x1 + x2 + x3)
    a = qgcomp_glm_ee(form, DAT, XNM, 4, Binomial(); link = LogitLink())
    b = qgcomp_glm_ee(form, DAT, XNM, 4, Binomial())
    @test coef(a) ≈ coef(b)
end

@testset "unsupported keywords and printing" begin
    form = @formula(y ~ x1 + x2 + x3)
    @test_throws ArgumentError qgcomp_glm_noboot(form, DAT, XNM, 4, Normal(); nonsense = 1)
    @test_throws ArgumentError qgcomp_glm_boot(form, DAT, XNM, 4, Normal(); nonsense = 1)
    @test_throws ArgumentError qgcomp_glm_ee(form, DAT, XNM, 4, Normal(); nonsense = 1)
    m = qgcomp_glm_noboot(form, DAT, XNM, 4, Normal())
    out = sprint(show, m)
    @test occursin("mixture", out)
    @test occursin("Scaled effect size", out)
end

end