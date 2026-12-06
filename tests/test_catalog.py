from policy_agent.ingest.catalog import classify


def test_charter_body():
    assert classify("公司章程（2024年12月修订）").key == "charter"


def test_charter_announcement_excluded():
    # 标题里有"公司章程"，但它是公告不是正文
    assert classify("关于修订《公司章程》的公告") is None


def test_charter_draft_excluded():
    assert classify("公司章程（草案）") is None


def test_amendment_table():
    assert classify("公司章程修订对照表").key == "charter_amendment_table"


def test_related_party():
    assert classify("关联交易管理制度（2025年12月）").key == "related_party"


def test_unknown():
    assert classify("2026年三季度报告") is None
