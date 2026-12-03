"""Set the simulation end time (ENDTIM of *CONTROL_TERMINATION).

Parameters
----------
end_time : float
    In the model's time unit: seconds for t-mm-s, milliseconds for kg-mm-ms.
all_cards : bool
    A model can carry several *CONTROL_TERMINATION cards (THUMS has two, in
    different files, with different end times; the one read last wins). With
    several and this false (the default) the run fails, lists them, and makes
    no version -- ask the user which one is meant, or whether all of them.

Lists every card's file and old value.
"""


def run(deck, *, end_time, all_cards=False):
    cards = list(deck.filter("*CONTROL_TERMINATION"))
    if not cards:
        raise SystemExit("the model has no *CONTROL_TERMINATION -- the run fails and "
                         "makes no version; Deck.add_control_termination adds one")

    def where(kw):
        src = deck.get_file_of_keyword(kw)
        return src.filename if src is not None else "?"

    for kw in cards:
        print(f"*CONTROL_TERMINATION in {where(kw)}: endtim {kw.endtim}")
    if len(cards) > 1 and not all_cards:
        raise SystemExit(f"{len(cards)} *CONTROL_TERMINATION cards -- ask the user "
                         "which is meant (all_cards=true sets every one); the run "
                         "fails and makes no version")
    try:
        done = deck.set_control_termination(float(end_time), all_cards=all_cards)
    except ValueError as exc:                     # a &parameter: nothing changed
        raise SystemExit(f"{exc} -- the run fails and makes no version") from None
    print(f"endtim -> {float(end_time):g} on {len(done)} card(s)")
