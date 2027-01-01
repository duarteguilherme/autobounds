import pytest
import numpy as np
from autobounds.DAG import DAG
from autobounds.causalProblem import *
from autobounds.Q import Q, clean_list, compare_lists
import pandas as pd
import io
from copy import deepcopy




def test_conditional_data():
    y = DAG()
    y.from_structure("Z -> X, X -> Y, U -> X, U -> Y", unob = "U")
    x = causalProblem(y, {'X': 2})
    z = Parser(y)
    datafile = io.StringIO('''X,Y,Z,prob
    0,0,0,0.05
    0,0,1,0.05
    0,1,0,0.1
    0,1,1,0.1
    1,0,0,0.15
    1,0,1,0.15
    1,1,0,0.2
    1,1,1,0.2''')
    x.set_estimand(x.p('Y(X=1)=1') - x.p('Y(X=0)=1'))
    x.load_data(datafile, cond = ['X'])
    z = x.write_program()
    assert 'objvar' in z.parameters
    assert 'X00.Y00' in z.parameters
    assert 'Z0' in z.parameters
    assert len(z.constraints) == 13
    assert z.constraints[5] ==  [['0.95', 'X00.Y00', 'Z0'], ['0.95', 'X00.Y01', 'Z0'], ['0.95', 'X01.Y00', 'Z0'], ['0.95', 'X01.Y01', 'Z0'], ['-0.05', 'X00.Y00', 'Z1'], ['-0.05', 'X00.Y01', 'Z1'], ['-0.05', 'X00.Y10', 'Z0'], ['-0.05', 'X00.Y10', 'Z1'], ['-0.05',   'X00.Y11', 'Z0'], ['-0.05', 'X00.Y11', 'Z1'], ['-0.05', 'X01.Y10', 'Z0'], ['-0.05', 'X01.Y11', 'Z0'], ['-0.05', 'X10.Y00', 'Z1'], ['-0.05', 'X10.Y01', 'Z1'], ['-0.05', 'X10.Y10', 'Z1'], ['-0.05', 'X10.Y11', 'Z1'], ['==']]



def test_set_ate():
    y = DAG()
    y.from_structure("Z -> X, X -> Y, U -> X, U -> Y", unob = "U")
    x = causalProblem(y, {'X': 2})
    x.set_estimand(x.p('Y(X=1)=1&X=0') - x.p('Y(X=0)=1&X=0'), div = x.p('X=0'))
    x.set_ate('X','Y', cond = 'X=0')
#    print(x.constraints)
    assert compare_lists(x.constraints[-1], x.constraints[2]) # Comparing two ways of setting the ATE
    # Notice that laws of probability are added twice due to setting two estimands. 
    # This problem cannot se solved of course, because it has two objective functions
    # Must check if denominators are not being added twice either.


def test_add_constraints():
    y = DAG()
    y.from_structure("Z -> X, X -> Y, U -> X, U -> Y, K -> X", unob = "U")
    x = causalProblem(y, {'X': 2})
    assert (1, 'Z0') in x.parameters
    x.set_p_to_zero(['Z0'])
    assert 'Z0' in x.zero_parameters
    x.add_constraint(Q([(-0.15, ['1']), (-0.15, ['1']), (1, ['X1111']), (-1, ['X1111', 'Z1']), (2, ['X1111'])]))
    assert [(-0.3, ['1']), (3, ['X1111']), (-1, ['X1111', 'Z1']), (1, ['=='])] in x.constraints
    x.add_constraint(Q([(1, ['X1110']), (-1, ['X1110', 'Z1']), (-1, ['X1110'])]))
    assert [(-1, ['X1110', 'Z1']), (1, ['=='])] in x.constraints


def test_respect_to():
    d = DAG('D -> Y')
    pro = causalProblem(d)
    with respect_to(pro):
        add_assumption(p('Y(D=1)=0&Y(D=0)=1'), '==', 0.0)
        set_estimand(E('Y(D=1)') - E('Y(D=0)'))
        load_data(raw =  pd.DataFrame({
                'D': [0,0,1,0,1,0,1,1,1,0,1,0,0,1],
                'Y': [0,1,1,0,0,0,1,0,1,1,0,0,1,1]
            })           )
#        print(solve())


def test_solve():
    d = DAG('D -> Y')
    pro = causalProblem(d)
    df =  pd.DataFrame({
                'D': [0,0,1,0,1,0,1,1,1,0,1,0,0,1],
                'Y': [0,1,1,0,0,0,1,0,1,1,0,0,1,1]
            })           
    pro.load_data(raw = df)
    pro.set_ate('D','Y')
    solution = pro.solve()
    assert solution['point lb primal'] <= 0.143
    assert solution['point lb primal'] >= 0.142

def test_load_raw():
    d = DAG('D -> Y')
    pro = causalProblem(d)
    df =  pd.DataFrame({
                'D': np.random.randint(0, 2, size=10),
                'Y': np.random.randint(0, 2, size=10)
            })           
    pro.load_data(raw = df)

def test_e():
    d = DAG()
    d.from_structure('D -> Y')
    problem = causalProblem(d, {'Y': 4})
    assert (problem.E('Y(D=1)') == problem.p('Y(D=1)=1') + problem.p('Y(D=1)=2') * Q(2) + problem.p('Y(D=1)=3') * Q(3) )
    assert (problem.E('Y') == problem.p('Y=1') + problem.p('Y=2') * 2 + problem.p('Y=3') * 3 )



def test_add_assumption():
    d = DAG('D -> Y')
    problem = causalProblem(d)
    zero_query = problem.p('Y(D=1)=0&Y(D=0)=1')
    zero_terms = {term[1][0] for term in zero_query._event}
    problem.add_assumption(zero_query, '==', 0.0)
    assert zero_terms.issubset(problem.zero_parameters)


def test_write_program_applies_deferred_zero_parameters():
    y = DAG()
    y.from_structure("Z -> X, X -> Y, U -> X, U -> Y, K -> X", unob = "U")
    x = causalProblem(y, {'X': 2})
    x.set_p_to_zero(['Z0'])
    program = x.write_program()
    assert 'Z0' not in program.parameters






@pytest.mark.usefixtures("inference_extra")
def test_solve_kl():
    ns = 1000
    K = 8
    o = 0.125
    alpha = 0.05
    result = solve_kl_p(ns=ns, K = K, o = o, alpha = alpha)
    assert result[0] > 0.09
    assert result[1] < 0.17

@pytest.mark.usefixtures("inference_extra")
def test_solve_kl_bug_log():
    ns = 20
    K = 8
    o = 0.0001
    alpha = 0.05
    result = solve_kl_p(ns=ns, K = K, o = o, alpha = alpha)
    assert result[0] == 0



def test_load_interventional_data(tmp_path):
    df_y_do_x = pd.DataFrame({
        'X': [0,0,1,1],
        'Y': [0,1,0,1],
        'prob': [0.4, 0.6, 0.1, 0.9]
        })
    dag = DAG()
    dag.from_structure("Z -> X, X -> Y, U -> X, U -> Y", unob = 'U')
    problem = causalProblem(dag)
    problem.load_data(df_y_do_x, do = ['X'])
    problem.set_ate('X','Y')
    program = problem.write_program()
    program.to_pip(str(tmp_path / 'test_do.pip'))
    res = program.run_scip()
    for endpoint in res[:2]:
        assert endpoint['primal'] == pytest.approx(0.3)
        assert endpoint['dual'] == pytest.approx(0.3)


@pytest.mark.usefixtures("inference_extra")
def test_solve_gaussian():
    res = solve_gaussian(nr = 100, o = [0.25, 0.25, 0.25, 0.25] , alpha = 0.05)

@pytest.mark.usefixtures("inference_extra")
def test_load_data_gaussian():
    datafile = io.StringIO('''X,Y,prob
    0,0,0.25
    0,1,0.25
    1,0,0.25
    1,1,0.25''')
    y = DAG()
    y.from_structure("U -> X, U -> Y", unob = 'U')
    x = causalProblem(y, {'X': 2})
    x.load_data_gaussian(datafile, N = 1000)
    p00_problem, p01_problem, p10_problem, p11_problem = [deepcopy(x) for i in range(4) ]
    p00_problem.set_estimand(x.p('X=0&Y=0'))
#    p01_problem.set_estimand(x.p('X=0&Y=1'))
#    p10_problem.set_estimand(x.p('X=1&Y=0'))
#    p11_problem.set_estimand(x.p('X=1&Y=1'))
#    p00 = p00_problem.write_program().run_couenne()
#    p01 = p01_problem.write_program().run_couenne()
#    p10 = p10_problem.write_program().run_couenne()
#    p11 = p11_problem.write_program().run_couenne()
#    p00_problem.write_program().to_pip('/home/beta/gauss.pip')


def test_load_pandas():
    data = pd.DataFrame({
        'X': [0,0,0,0,1,1,1,1],
        'Y': [0,0,1,1,0,0,1,1],
        'Z': [0,1,0,1,0,1,0,1],
        'prob': [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]
        })
    y = DAG()
    y.from_structure("Z -> Y, X -> Y, U -> X, U -> Y", unob = 'U')
    x = causalProblem(y, {'X': 2})
    x.load_data(data) # No need to assert

@pytest.mark.usefixtures("inference_extra")
def test_load_data_kl():
    datafile = io.StringIO('''X,Y,Z,prob
    0,0,0,0.125
    0,0,1,0.125
    0,1,0,0.125
    0,1,1,0.125
    1,0,0,0.125
    1,0,1,0.125
    1,1,0,0.125
    1,1,1,0.125''')
    datafile2 = deepcopy(datafile)
    y = DAG()
    y.from_structure("Z -> Y, X -> Y, U -> X, U -> Y", unob = 'U')
    x = causalProblem(y, {'X': 2})
    x.load_data_kl(datafile, N = 1000)
    assert -1 * x.constraints[-1][-2][0] == solve_kl_p(ns = 1000, K = 8, o = 0.125, alpha = 0.05)[1]




def test_check_constraints():
    y = DAG()
    y.from_structure("Z -> X, X -> Y, U -> X, U -> Y", unob = "U")
    x = causalProblem(y, {'X': 2})
    datafile = io.StringIO('''X,Y,Z,prob
    0,0,0,0.05
    0,0,1,0.05
    0,1,0,0.1
    0,1,1,0.1
    1,0,0,0.15
    1,0,1,0.15
    1,1,0,0.2
    1,1,1,0.2''')
    x.load_data(datafile, formulation="joint")
    x.check_constraints()
    assert (0.5, ['X00.Y00', '1']) in x.constraints[0]


def test_conditional_estimand():
    y = DAG()
    y.from_structure("X -> Y, U -> X, U -> Y", unob = "U")
    x = causalProblem(y, {'X': 2})
    z = Parser(y)
    x.set_estimand(x.p('Y(X=1)=1') - x.p('Y(X=0)=1'), div = x.p('X=0'))
    assert Q(x.constraints[-1]) ==  Q('X0.Y01') + Q('X1.Y01') - Q('X0.Y10') - Q('X1.Y10') - ( x.p('X=0') * Q('objvar') ) + Q('==')


def test_causalproblem():
    y = DAG()
    y.from_structure("Z -> X, X -> Y, U -> X, U -> Y", unob = "U")
    x = causalProblem(y, {'X': 2})
    z = Parser(y)
    datafile = io.StringIO('''X,Y,Z,prob
    0,0,0,0.05
    0,0,1,0.05
    0,1,0,0.1
    0,1,1,0.1
    1,0,0,0.15
    1,0,1,0.15
    1,1,0,0.2
    1,1,1,0.2''')
    x.set_estimand(x.p('Y(X=1)=1') - x.p('Y(X=0)=1'))
    x.load_data(datafile, formulation="joint")
    z = x.write_program()
    assert 'objvar' in z.parameters
    assert 'X00.Y00' in z.parameters
    assert len(z.constraints) == 10
#[['0.05'], ['0.5', 'X00.Y00'], ['0.5', 'X00.Y01'], ['0.5', 'X01.Y00'], ['0.5', 'X01.Y01'], ['==']]
    assert z.constraints[1] == [['X00.Y01'], ['X01.Y01'], ['X10.Y01'], ['X11.Y01'], ['-1', 'X00.Y10'], ['-1', 'X01.Y10'], ['-1', 'X10.Y10'], ['-1', 'X11.Y10'], ['-1', 'objvar'], ['==']]
    assert z.constraints[2] == [['0.5', 'X00.Y00'], ['0.5', 'X00.Y01'], ['0.5', 'X01.Y00'], ['0.5', 'X01.Y01'], ['-0.05'], ['==']]

def test_replace_first_nodes():
    assert replace_first_nodes([('Z0', 0.5), ('Z1', 0.5)], 
            (1, ['X00.Y10', 'Z0'])) == (0.5, ['X00.Y10', '1'])


@pytest.mark.parametrize('edges', [
    'Z -> Y, X -> Y, U -> X, U -> Y',
    'Z -> Y, U -> Z, X -> Y, U -> Y, U -> X',
])
@pytest.mark.parametrize('estimand,expected', [
    ('X=0&Y=0&Z=1', (0.125, 0.125)),
    (None, (-0.5, 0.5)),
])
def test_load_data_constrains_observed_cells_and_ate(edges, estimand, expected):
    from itertools import product
    data = pd.DataFrame(product(range(2), repeat=3), columns=['X', 'Y', 'Z'])
    data['prob'] = 0.125
    problem = causalProblem(DAG(edges, unob='U'))
    problem.load_data(data)
    problem.add_prob_constraints()
    if estimand is None:
        problem.set_ate('X', 'Y')
    else:
        problem.set_estimand(problem.p(estimand))
    result = problem.write_program().run_scip(verbose=False)
    for endpoint, value in zip(result[:2], expected):
        assert endpoint['primal'] == pytest.approx(value)
        assert endpoint['dual'] == pytest.approx(value)


def test_transform_constraint():
    assert transform_constraint([(1, ['X00.Y01']), (1, ['X01.Y01']), (1, ['X10.Y01']),
        (1, ['X11.Y01']), (-1, ['X00.Y10']), (-1, ['X01.Y10']), 
        (-1, ['X10.Y10']), (-1, ['X11.Y10']), (-1, ['1', 'objvar'])]) == [['X00.Y01'], 
                ['X01.Y01'], ['X10.Y01'], ['X11.Y01'], ['-1', 'X00.Y10'],
                ['-1', 'X01.Y10'], ['-1', 'X10.Y10'], ['-1', 'X11.Y10'], ['-1', 'objvar']]
    model = DAG()
    model.from_structure("D -> Y, D -> M, M -> Y, U -> Y, U -> M", unob = "U")
    problem = causalProblem(model)
#    problem.set_p_to_zero([ x[1][0] for x in problem.p('M(D=0)=1&M(D=1)=0') ])
    problem.set_p_to_zero(problem.p('M(D=0)=1&M(D=1)=0'))
    problem.set_estimand(problem.p('Y(D=1)=1') - problem.p('Y(D=0)=1'),div = problem.p('M=1'))
    problem.constraints[-1]
    program = problem.write_program()
    assert program.constraints[-1] == [['M00.Y0010'], ['M00.Y0011'], ['M00.Y0110'], ['M00.Y0111'], ['M01.Y0001'], ['M01.Y0011'], ['M01.Y0101'], ['M01.Y0111'], ['M11.Y0001'], ['M11.Y0011'], ['M11.Y1001'], ['M11.Y1011'], ['-1', 'M00.Y1000'], ['-1', 'M00.Y1001'], ['-1', 'M00.Y1100'], ['-1', 'M00.Y1101'], ['-1', 'M01.Y1000'], ['-1', 'M01.Y1010'], ['-1', 'M01.Y1100'], ['-1', 'M01.Y1110'], ['-1', 'M11.Y0100'], ['-1', 'M11.Y0110'], ['-1', 'M11.Y1100'], ['-1', 'M11.Y1110'], ['-1', 'D0', 'M11.Y0000', 'objvar'], ['-1', 'D0', 'M11.Y0001', 'objvar'], ['-1', 'D0','M11.Y0010', 'objvar'], ['-1', 'D0', 'M11.Y0011', 'objvar'], ['-1', 'D0', 'M11.Y0100', 'objvar'], ['-1', 'D0', 'M11.Y0101', 'objvar'], ['-1', 'D0', 'M11.Y0110', 'objvar'], ['-1', 'D0', 'M11.Y0111', 'objvar'], ['-1', 'D0', 'M11.Y1000', 'objvar'], ['-1', 'D0', 'M11.Y1001', 'objvar'], ['-1', 'D0', 'M11.Y1010', 'objvar'], ['-1', 'D0', 'M11.Y1011', 'objvar'], ['-1', 'D0', 'M11.Y1100', 'objvar'], ['-1', 'D0', 'M11.Y1101', 'objvar'], ['-1', 'D0', 'M11.Y1110', 'objvar'], ['-1', 'D0', 'M11.Y1111', 'objvar'], ['-1', 'D1', 'M01.Y0000', 'objvar'], ['-1', 'D1', 'M01.Y0001', 'objvar'], ['-1', 'D1', 'M01.Y0010', 'objvar'], ['-1', 'D1', 'M01.Y0011', 'objvar'], ['-1', 'D1', 'M01.Y0100', 'objvar'], ['-1', 'D1', 'M01.Y0101', 'objvar'], ['-1', 'D1', 'M01.Y0110', 'objvar'], ['-1', 'D1', 'M01.Y0111', 'objvar'], ['-1', 'D1', 'M01.Y1000', 'objvar'], ['-1', 'D1', 'M01.Y1001', 'objvar'], ['-1', 'D1', 'M01.Y1010', 'objvar'], ['-1', 'D1', 'M01.Y1011', 'objvar'], ['-1', 'D1', 'M01.Y1100', 'objvar'], ['-1', 'D1', 'M01.Y1101', 'objvar'], ['-1', 'D1', 'M01.Y1110', 'objvar'], ['-1', 'D1', 'M01.Y1111', 'objvar'], ['-1', 'D1', 'M11.Y0000', 'objvar'], ['-1', 'D1', 'M11.Y0001', 'objvar'], ['-1', 'D1', 'M11.Y0010', 'objvar'], ['-1', 'D1', 'M11.Y0011', 'objvar'], ['-1', 'D1', 'M11.Y0100', 'objvar'], ['-1', 'D1', 'M11.Y0101', 'objvar'], ['-1', 'D1', 'M11.Y0110', 'objvar'], ['-1', 'D1', 'M11.Y0111', 'objvar'], ['-1', 'D1', 'M11.Y1000', 'objvar'], ['-1', 'D1', 'M11.Y1001','objvar'], ['-1', 'D1', 'M11.Y1010', 'objvar'], ['-1', 'D1', 'M11.Y1011', 'objvar'], ['-1', 'D1', 'M11.Y1100', 'objvar'], ['-1', 'D1', 'M11.Y1101', 'objvar'], ['-1', 'D1', 'M11.Y1110', 'objvar'], ['-1', 'D1', 'M11.Y1111', 'objvar'], ['==']]


def test_root_substitution_does_not_mutate_input_term():
    term = (2, ['Z0', 'Z0', 'X'])
    assert replace_first_nodes([('Z0', 0.5)], term) == (0.5, ['1', '1', 'X'])
    assert term == (2, ['Z0', 'Z0', 'X'])


@pytest.mark.parametrize("estimand, expected", [("mean", 1.5), ("signed", -0.6)])
def test_conditional_bounds_match_observed_stratum(estimand, expected):
    problem = Bounder(DAG("X -> Y"), {"Y": 3})
    problem.load_data(pd.DataFrame({
        "X": [0, 0, 0, 1, 1, 1],
        "Y": [0, 1, 2, 0, 1, 2],
        "prob": [.3, .1, .1, .05, .15, .3],
    }))
    if estimand == "mean":
        problem.set_estimand(problem.E("Y", cond="X=1"))
    else:
        problem.set_estimand(problem.p("Y=2", cond="X=1", sign=-1))
    bounds = problem.write_program().run_scip(verbose=False, limits=(-2, 2))
    for endpoint in bounds[:2]:
        assert endpoint["primal"] == pytest.approx(expected)
        assert endpoint["dual"] == pytest.approx(expected)


@pytest.mark.parametrize("loader", ["load_data", "load_data_gaussian", "load_data_kl"])
def test_conditional_equations_follow_grouped_rows(loader):
    """P(Y|D) uses the matching denominator after reordering or splitting a cell."""
    if loader != "load_data":
        pytest.importorskip("scipy")
        pytest.importorskip("statsmodels")
    table = pd.DataFrame({"D": [0, 0, 1, 1], "Y": [0, 1, 0, 1], "prob": [.8, .2, .3, .7]})
    shuffled = table.iloc[[2, 0, 3, 1, 0]].copy()
    shuffled.loc[shuffled.index == 0, "prob"] = .4
    models = []
    for data in (table, shuffled):
        model = Bounder(DAG("D -> Y"))
        options = {} if loader == "load_data" else {"N": 1000}
        getattr(model, loader)(data, cond=["D"], optimize=False, **options)
        models.append(model)
    assert models[0].constraints == models[1].constraints
    if loader == "load_data":
        for model in models:
            # Give both conditioning groups substantial mass for the numerical solve.
            model.load_data(pd.DataFrame({"D": [0, 1], "prob": [.5, .5]}))
            model.set_ate("D", "Y")
            result = model.solve(verbose_result=False, theta=-1)
            for side in ("lb", "ub"):
                for kind in ("primal", "dual"):
                    assert result[f"point {side} {kind}"] == pytest.approx(.5, abs=1e-5)
