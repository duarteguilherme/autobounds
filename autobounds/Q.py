# This class defines results from Q, which translates to strata events defined as probability over variables (P)
# See documentation for details
# 
from fractions import Fraction


def remove_one(part):
    """
    Removes the element `1` or `'1'` from the second part of an algebraic term 
    if it exists, as it is considered redundant. For example, given a term 
    like (1, ['Z0', 'X00', 1]), the result will be (1, ['Z0', 'X00']).
    
    Args:
        part (list): The second part of an algebraic term (a list of elements).

    Returns:
        list: The cleaned list with `1` or `'1'` removed, if present.
    """
    return [k for k in part if str(k) != '1'] or ['1']


def remove_zero_scalars(lst):
    """Removes terms with a scalar of 0."""
    return [term for term in lst if term[0] != 0]

def remove_duplicates(lst):
    """Combines terms with the same multiplicative part by summing their scalars."""
    result = {}
    for scalar, terms in lst:
        key = tuple(terms)
        if key in result:
            result[key] += scalar  # Combine scalars
        else:
            result[key] = scalar
    return [(scalar, list(key)) for key, scalar in result.items()]

def order_internal_lists(lst):
    """Orders the internal lists in each term alphabetically."""
    return [(scalar, sorted(terms)) for scalar, terms in lst]

def clean_list(lst):
    """Cleans the list by removing zero scalars, combining duplicates, 
    ordering internal lists alphabetically, and handling '1'."""
    # Accumulate in insertion order without materializing intermediate lists.
    totals = {}
    for scalar, terms in lst:
        if (isinstance(terms, (list, tuple)) and len(terms) == 1
                and isinstance(terms[0], str)):
            key = (terms[0],)
        else:
            key = tuple(sorted(remove_one(terms)))
        if key in totals:
            totals[key] += scalar
        else:
            totals[key] = scalar
    return [(scalar, list(key)) for key, scalar in totals.items() if scalar != 0]


def add_list(lst, addlst):
    """Adds addlst to lst based on the algebraic structure."""
    if lst is None or len(lst) == 0:
        return clean_list(addlst)
    if addlst is None or len(addlst) == 0:
        return clean_list(lst)

    # Combine the two lists
    combined = lst + addlst

    # Clean the combined list (remove zeros, combine duplicates, and handle '1')
    return clean_list(combined)

def sub_list(lst, sublst):
    """Subtracts sublst from lst based on the algebraic structure."""
    if lst is None or len(lst) == 0:
        # Negate all scalars in sublst and clean
        return clean_list([(-scalar, terms) for scalar, terms in sublst])
    if sublst is None or len(sublst) == 0:
        return clean_list(lst)
    # Negate all scalars in sublst
    negated_sublst = [(-scalar, terms) for scalar, terms in sublst]
    # Combine lst with the negated sublst
    combined = lst + negated_sublst
    # Clean the combined list (remove zeros, combine duplicates, and handle '1')
    return clean_list(combined)

def mul_list(lst1, lst2):
    """
    Multiplies two lists of algebraic terms.
    
    Args:
        lst1 (list): A list of terms, where each term is a tuple (scalar, [multiplicative parts]).
        lst2 (list): A list of terms, where each term is a tuple (scalar, [multiplicative parts]).
    
    Returns:
        list: A cleaned list of terms resulting from the multiplication.
    """
    result = []
    for scalar1, parts1 in lst1:
        for scalar2, parts2 in lst2:
            # Multiply scalars and concatenate multiplicative parts
            new_scalar = scalar1 * scalar2
            new_parts = parts1 + parts2
            result.append((new_scalar, new_parts))
    
    # Clean the result to simplify it
    return clean_list(result)

def ensure_q_instance(obj):
    """
    Ensures that the given object is an instance of the Q class.
    
    Args:
        obj: The object to check and convert.
    
    Returns:
        Q: An instance of the Q class.
    
    Raises:
        TypeError: If the object cannot be converted to an instance of Q.
    """
    if not isinstance(obj, Q):
        try:
            obj = Q(obj)
        except Exception as e:
            raise TypeError("The provided object cannot be converted to an instance of Q.") from e
    return obj

def compare_lists(lst1, lst2):
    """
    Compares two lists of algebraic terms for equality after cleaning them.
    
    Args:
        lst1 (list): First list of terms.
        lst2 (list): Second list of terms.
    
    Returns:
        bool: True if the cleaned lists are equal, False otherwise.
    """
    # Clean both lists
    cleaned_lst1 = clean_list(lst1)
    cleaned_lst2 = clean_list(lst2)
    
    # Compare the cleaned lists
    result = sub_list(cleaned_lst1, cleaned_lst2)
    
    # Check if the result is empty (all terms cancel out)
    return all(abs(scalar) < 1e-9 for scalar, _ in result)


def get_str_q(qlst):
    """Format a sum of terms using the existing query display convention."""
    terms = []
    for coefficient, factors in qlst or []:
        if coefficient == 1:
            prefix = ""
        elif coefficient == -1:
            prefix = "-*"
        else:
            prefix = f"{coefficient}*"
        terms.append(prefix + "*".join(factors))
    return " + ".join(terms)


class Q:
    def __init__(self, event, cond=None):
        self._event = clean_list(self.verify_list(event))
        # Products of marginal probabilities cannot be standardized by
        # averaging. A parsed joint event is marked separately by Bounder.p.
        self._product = getattr(event, "_product", None)
        if self._product is None:
            self._product = any(len(names) > 1 for _, names in self._event)
        self._cond = cond
        if cond is not None:
            self._cond = clean_list(self.verify_list(cond))
            if len(self._cond) == 0 or self._cond[0][0] == 0:
                raise Exception("Condition cannot have probability zero")

    def verify_list(self, lst):
        if lst is None or isinstance(lst, list):
            return lst
        if isinstance(lst, str):
            return [(1, [lst])]
        if isinstance(lst, (int, float, Fraction)):
            return [(1 * lst, ['1'])]
        if isinstance(lst, Q):
            return lst._event
        raise TypeError('Q() argument must be an int, float, Fraction, or str')

    def __eq__(self, q2):
        q2 = ensure_q_instance(q2)
        if (self._cond is None) != (q2._cond is None):
            return False
        return (compare_lists(self._event, q2._event)
                and (self._cond is None or compare_lists(self._cond, q2._cond)))

    def __str__(self):
        event = f"Event: {get_str_q(self._event)}"
        if self._cond is None:
            return event
        return f"{event} \nCondition: {get_str_q(self._cond)}"

    __repr__ = __str__

    def _combine(self, other, *, subtract):
        """Align denominators once for sums and differences of conditional queries."""
        other = ensure_q_instance(other)
        left, right = self._event, other._event
        if self._cond is None and other._cond is None:
            if subtract:
                right = [(-coefficient, terms) for coefficient, terms in right]
            result = Q(left + right)
            result._product = self._product or other._product
            return result

        if self._cond is None:
            denominator = other._cond
            left = mul_list(left, denominator)
        elif other._cond is None:
            denominator = self._cond
            right = mul_list(right, denominator)
        elif compare_lists(self._cond, other._cond):
            denominator = self._cond
        else:
            denominator = mul_list(self._cond, other._cond)
            left = mul_list(left, other._cond)
            right = mul_list(right, self._cond)
        combine = sub_list if subtract else add_list
        return Q(combine(left, right), cond=denominator)

    def __add__(self, q2):
        return self._combine(q2, subtract=False)

    def __sub__(self, q2):
        return self._combine(q2, subtract=True)

    def __mul__(self, q2):
        q2 = ensure_q_instance(q2)
        event = mul_list(self._event, q2._event)
        if self._cond is not None and q2._cond is not None:
            return Q(event, mul_list(self._cond, q2._cond))
        if self._cond is not None or q2._cond is not None:
            return Q(event, self._cond if self._cond is not None else q2._cond)

        def nonconstant(query):
            return any(names and names != ["1"] for _, names in query._event)

        result = Q(event)
        result._product = (self._product or q2._product or
                           (nonconstant(self) and nonconstant(q2)))
        return result

    def __rmul__(self, q2):
        """Support scalar-left multiplication such as 2 * Q('X')."""
        return self.__mul__(q2)

    def clean(self):
        self._event = clean_list(self._event)
        if self._cond is not None:
            self._cond = clean_list(self._cond)


Query = Q    
