"""Run python -m examples.point_identification for three population effects."""
from autobounds import identify_ate
from examples.rectangular_identification import adjustment, fixture, front_door, napkin


def main():
    for design in (adjustment, front_door, napkin):
        graph, data, reference = fixture(design)
        result = identify_ate(graph, "X", "Y", data)
        print(design.__name__, result.method, result.status, result.value)
        if result.formula:
            print(result.formula)
        if result.risks:
            print("Control and treated risks", *result.risks)
        if not result.exact or result.value != reference:
            raise AssertionError(result.reason or "Unexpected effect")


if __name__ == "__main__":
    main()
