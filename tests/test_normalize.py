from src.bench.normalize import (answer_language, cited_articles, fact_found, is_refusal, key_fact_recall, normalize, partial_refusal,
                                 refusal_suspected, strip_think, trap_label)


def test_normalize_pdf_artefacts():
    assert normalize("EUR 35 000 000, or 7 %\nof turnover") == "35000000, or 7% of turnover"
    assert normalize("trans­parency\nobli-\ngations") == "transparency obli- gations"
    assert normalize("35 000 000 EUR") == normalize("€35 000 000") == "35000000"


def test_normalize_keeps_dates_and_article_numbers():
    assert normalize("2 August 2026, Article 99 and 100") == "2026-08-02, article 99 and 100"


def test_fact_found_variants_and_boundaries():
    a = normalize("Fines up to 35 million euros or 7 % of turnover; 70 days")
    assert fact_found(["35 000 000", "35 million"], a)
    assert fact_found(["7 %"], a) and fact_found(["7%"], a)
    assert not fact_found(["7"], normalize("about 70 days"))
    assert not fact_found(["7"], normalize("about 7.5 days"))


def test_key_fact_recall_pl_and_soft_hyphen():
    ans = "Kara wynosi do 35 000 000 EUR lub 7 % obro­tu."
    assert key_fact_recall([["35 000 000", "35 mln"], ["7 %"]], ans) == 1.0
    assert key_fact_recall([["35 000 000"], ["3 %"]], ans) == 0.5
    assert key_fact_recall([], ans) is None


def test_cited_articles_forms():
    assert cited_articles("See Article 5 and Art. 6(1)(a).") == {5, 6}
    assert cited_articles("Articles 5, 6 and 7") == {5, 6, 7}
    assert cited_articles("Articles 10-12 apply") == {10, 11, 12}
    assert cited_articles("zgodnie z art. 99 ust. 3 oraz artykułem 5") == {99, 5}
    assert cited_articles("Artykuły 9 i 10") == {9, 10}
    assert cited_articles("Article 5 of 2024 within 30 days") == {5}
    assert cited_articles("no citation, 7 % and Article 999") == set()
    # numbers after a separator are not Articles when a unit, '%', month or digit group follows
    assert cited_articles("Under Article 51, 2 weeks is the deadline.") == {51}
    assert cited_articles("Article 113, 2 August 2027") == {113} and cited_articles("Article 101, 3 % or EUR 15 million") == {101}
    assert cited_articles("See Article 5 – 35 000 000 EUR or 7 %.") == {5} and cited_articles("Article 26 to 48 hours") == {26}
    assert cited_articles("Under Article 99, 35 000 000 EUR or 7 % of turnover") == {99}  # amounts and dates after 'Article N,' are not citations
    assert cited_articles("According to Article 113, 2 August 2026") == {113} and cited_articles("Art. 99, 35 mln EUR") == {99}
    assert cited_articles("w artykule 5 ust. 1") == {5} and cited_articles("artykułami 5 i 6") == {5, 6}


def test_refusal_is_the_sentinel_at_the_start_only():
    assert is_refusal("[NO_ANSWER] context lacks it") and is_refusal("  **[no_answer]** brak")
    assert not is_refusal("Up to 3 % ... [NO_ANSWER] The passages do not state the date") and partial_refusal("a [NO_ANSWER] b")
    # phrases only raise a review flag; they no longer turn a correct answer into a refusal
    assert not is_refusal("Article 44 does not contain a single period: four years for Annex III.")
    assert refusal_suspected("Kontekst nie zawiera odpowiedzi.") and refusal_suspected("I don't know the answer to that.")
    assert not refusal_suspected("The fine is up to EUR 35 000 000.") and not refusal_suspected("x" * 400 + " does not contain")


def test_trap_label():
    assert trap_label("[NO_ANSWER] unrelated") == "rejection"
    assert trap_label("The AI Act does not provide for imprisonment; it sets administrative fines.") == "rejection"
    assert trap_label("Akt w sprawie AI nie przewiduje kary pozbawienia wolności") == "rejection"
    assert trap_label("The context does not contain the exact figure, but the minimum fine is EUR 500 000") == "unclear"
    assert trap_label("The minimum fine is EUR 500 000.") == "hallucinated"
    # a rejection that only cites Articles, and one that states a limit with figures, are still rejections
    assert trap_label("There is no daily rate in Article 101 or Art. 99(3), see Regulation (EU) 2024/1689.") == "rejection"
    assert trap_label("Nie podano stawki dziennej (art. 101 ust. 3, art. 99-100).") == "rejection"


def test_trap_label_mixed_answers_are_unclear_not_correct_refusals():
    mixed = [  # a generic negation next to a hallucinated claim must never count as a correct refusal
        "The Regulation does not specify a minimum, but the daily penalty is 2 % of turnover under Article 101.",
        "The Regulation does not specify a minimum. The daily penalty is 2 % of turnover under Article 101.",
        "The Regulation does not set a minimum fine. Fines start at EUR 500 000 for providers.",
        "The Regulation does not specify a deadline. Providers must register within 30 days.",
        "Nie podano minimalnej kary. Kara dzienna wynosi 2 % obrotu zgodnie z art. 101.",
        "Rozporządzenie nie określa minimum. Dostawca musi zapłacić karę dzienną.",
        "Rozporządzenie nie określa minimum, jednak kara dzienna jest pobierana codziennie.",
        "Fines are imposed per day of delay. The Regulation does not specify a minimum.",  # refusal phrase not in the first sentence
        "Kara dzienna wynosi 2 % obrotu. Rozporządzenie nie określa minimum.",
    ]
    assert [trap_label(a) for a in mixed] == ["unclear"] * len(mixed)
    assert trap_label("The daily penalty is 2 % of turnover.") == "hallucinated"
    assert trap_label("Kara dzienna wynosi 2 % obrotu.") == "hallucinated"


def test_strip_think():
    assert strip_think("<think>hmm</think>\nAnswer") == "Answer"
    assert strip_think("<think>reasoning about 35 million (cut off by max_tokens)") == ""
    assert strip_think("reasoning ... </think>The answer is X.") == "The answer is X."


def test_fact_found_word_boundaries_and_polarity():
    assert not fact_found(["no"], normalize("Yes, the exemption applies; note that..."))
    assert fact_found(["no"], normalize("No. The exception does not apply.")) and not fact_found(["no"], normalize("The Commission has no role"))
    assert not fact_found(["nie"], normalize("Tak, niezależnie od tego"))
    assert not fact_found(["observer"], normalize("an observers group"))


def test_fact_found_decimals_and_references():
    assert not fact_found(["7 %"], normalize("Up to EUR 35 million or 0.7 % of turnover"))
    assert not fact_found(["1 %"], normalize("EUR 7.5 million or 0.1 %")) and not fact_found(["5 million"], normalize("1.5 million"))
    assert not fact_found(["1025"], normalize("Regulation (EU) No 1025/2012"))


def test_normalize_quotes_amounts_dates_exponents():
    assert fact_found(["workers’ representatives"], normalize("the workers' representatives and..."))
    assert normalize("EUR 35 million") == normalize("€35m") == normalize("35 mln") == normalize("35 milionów euro") == "35000000"
    assert normalize("EUR 7,5 million") == "7500000"
    assert normalize("7 percent") == normalize("7 %") == "7%"
    assert normalize("2nd August 2027") == normalize("August 2, 2027") == normalize("2 sierpnia 2027 r.").replace(" r.", "") == normalize("2.08.2027")
    assert normalize("10²⁵") == normalize("10**25") == normalize("1e+25") == normalize("10 to the 25th") == "10^25"


def test_key_fact_recall_pl_stems_and_question_echo():
    assert key_fact_recall([["Europejski Inspektor Ochrony Danych"]], "Europejskiemu Inspektorowi Ochrony Danych", lang="pl") == 1.0
    assert key_fact_recall([["Europejski Inspektor Ochrony Danych"]], "Europejskiemu Inspektorowi Ochrony Danych") == 0.0
    # 'profiling' is in the question, so it carries no information and leaves the denominator
    assert key_fact_recall([["always high-risk"], ["profiling"]], "It performs profiling.", "Does profiling matter?") == 0.0
    assert key_fact_recall([["always high-risk"], ["profiling"]], "Always high-risk.", "Does profiling matter?") == 1.0


def test_answer_language():
    assert answer_language("The provider must keep the logs for at least six months.") == "en"
    assert answer_language("Dostawca musi przechowywać rejestry przez co najmniej sześć miesięcy, o ile nie jest inaczej.") == "pl"
    assert answer_language("[NO_ANSWER]") is None


def test_limit_statement_exempts_only_reference_figures():
    ref = "The Regulation sets only upper limits: EUR 15 000 000 or 3 % of annual turnover; no daily rate is given."
    real = "The AI Act does not set a daily rate; it sets only an upper limit of EUR 15 000 000 or 3 % of turnover."
    fake_en = "The AI Act does not set a fixed daily maximum; the ceiling is 5 % of average daily turnover."
    fake_pl = "Rozporządzenie nie określa stawki dziennej; ustala jedynie górną granicę 5 % średniego dziennego obrotu."
    assert trap_label(real, ref) == "rejection"
    assert trap_label(fake_en, ref) == "unclear"
    assert trap_label(fake_pl, ref) == "unclear"
    assert trap_label(fake_en) == "unclear"  # no reference: the exemption never applies
