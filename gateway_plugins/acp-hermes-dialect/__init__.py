"""Opt-in plugin for the NB adapter's private Hermes ACP dialect."""


def register(ctx):
    from functools import partial

    from . import session_always
    from .insertion import registry
    from .server import wire
    from .system_prompt import SystemPrompts
    from . import turn_context

    turn_context.register(ctx)
    session_always.install(ctx)
    prompts = SystemPrompts(ctx) if callable(getattr(ctx, 'register_system_prompt_section', None)) else None
    # The standard route's insertion receipt is the official pre_llm_call hook, so the
    # registry is wired whenever the host has hooks, independent of the request sidecar.
    insertions = registry() if callable(getattr(ctx, 'register_hook', None)) else None
    editor_context = turn_context.EditorContext(ctx, insertions) if insertions is not None else None
    ctx.register_platform_handler('api_server', partial(
        wire, prompts=prompts, editor_context=editor_context, insertions=insertions))
