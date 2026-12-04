from hypothesis import given, strategies as st
from voiceguard.pii import (luhn_valid, luhn_check_digit, verhoeff_valid, verhoeff_check_digit, find_pii)

digits = st.text(alphabet="0123456789", min_size=5, max_size=18)


def test_known_vectors():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")
    assert verhoeff_valid("2363")              # canonical Verhoeff example


@given(digits)
def test_check_digits_always_validate(d):
    assert luhn_valid(d + luhn_check_digit(d))
    assert verhoeff_valid(d + verhoeff_check_digit(d))


@given(digits, st.integers(0, 30), st.integers(1, 9))
def test_verhoeff_detects_every_single_digit_error(d, pos, delta):
    full = d + verhoeff_check_digit(d)
    i = pos % len(full)
    bad = full[:i] + str((int(full[i]) + delta) % 10) + full[i + 1:]
    assert not verhoeff_valid(bad)


@given(digits, st.integers(0, 30))
def test_verhoeff_detects_adjacent_transpositions(d, pos):
    full = d + verhoeff_check_digit(d)
    i = pos % (len(full) - 1)
    if full[i] != full[i + 1]:
        sw = full[:i] + full[i + 1] + full[i] + full[i + 2:]
        assert not verhoeff_valid(sw)


def test_card_formats_and_decoys():
    card = "4111111111111111"
    for t in [card, "4111 1111 1111 1111", "4111-1111-1111-1111", "４１１１１１１１１１１１１１１１",
              "four one one one one one one one one one one one one one one one",
              "four triple one, one one one one, double one one one, one one one one"]:
        assert [h.kind for h in find_pii(f"your card is {t}")] == ["CARD"], t
    assert find_pii("reference 4111 1111 1111 1112") == []        # Luhn-invalid
    assert find_pii("card ending in 1111") == []                   # masked is allowed


def test_pan_and_spaced_pan():
    assert [h.kind for h in find_pii("PAN is ABCPE1234F")] == ["PAN"]
    assert [h.kind for h in find_pii("P A N is A B C P E 1 2 3 4 F")] == ["PAN"]
    assert find_pii("ABCQE1234F") == []                            # 4th char not a valid holder type
