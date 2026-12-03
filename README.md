# pairwise-onboarding-state

## 领域

应用开发

## 主题

新手引导状态机

## 说明

进度按步骤落盘、新增按仅补差、浮层按层级排队。

## 目录

- `mobile/__init__.py`
- `mobile/onboarding.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_onboarding.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
