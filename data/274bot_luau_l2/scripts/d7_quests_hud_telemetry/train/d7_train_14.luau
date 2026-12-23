manifest {
    apiVersion = 2,
    name = "Path-to-Progress Cross-Verifier",
    version = "1.0.0",
    author = "quest-qa",
    description = "Cross-checks quest tab status, path stages, and live questProgress rows.",
    category = "Quests",
    tags = { "quests", "verification", "paths" },
    settings = {
        quest = { type = "string", default = "Cook's Assistant", label = "Quest name" },
    },
    capabilities = {},
}

local verdict = {
    quest = "",
    tabStatus = "unknown",
    progColour = "unknown",
    colourMatch = false,
    stageVal = "unknown",
    inPathStages = false,
}

return {
    tick = function(api: Api)
        local q = api.settings.str("quest", "Cook's Assistant")
        verdict.quest = q
        local paths = api.questPaths()
        local tab = api.questStatus(q)
        verdict.tabStatus = if tab.ok and tab.status ~= nil then tab.status else "unknown"

        local prog = api.questProgress(q)
        if prog.kind == "done" and prog.value ~= nil and prog.value.row ~= nil then
            local row = prog.value.row
            verdict.progColour = row.colour
            verdict.colourMatch = (row.colour == verdict.tabStatus)
            verdict.stageVal = if row.stage.state == "known" then (row.stage.value or "") else "unknown"
            for _, p in ipairs(paths) do
                if p.display == q or p.id == row.quest then
                    for _, s in ipairs(p.stages) do
                        if s == verdict.stageVal then
                            verdict.inPathStages = true
                        end
                    end
                end
            end
        end
        api.log("CrossVerify", verdict.quest, "match=" .. tostring(verdict.colourMatch), "stage=" .. verdict.stageVal)
        api.stop("Cross-verification complete")
    end,
    onPaint = function(ctx: PaintContext)
        local banner = ctx:createLinearGradient(16, 12, 340, 12)
        banner:addColorStop(0, if verdict.colourMatch then "#065f46" else "#7c2d12")
        banner:addColorStop(1, "#1e293b")
        ctx.fillStyle = banner
        ctx:fillRect(16, 12, 324, 62)

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#ffffff"
        ctx:fillText("Cross-Verify: " .. verdict.quest, 26, 30)

        ctx.font = "11px monospace"
        local line = string.format("Tab:%s == Prog:%s (%s)", verdict.tabStatus, verdict.progColour, tostring(verdict.colourMatch))
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(line, 26, 48)
        local stLine = string.format("Stage:%s | InPath:%s", verdict.stageVal, tostring(verdict.inPathStages))
        local ok, m = pcall(function() return ctx:measureText(stLine) end)
        local w = if ok and m ~= nil then m.width else #stLine * 7
        ctx.fillStyle = "#93c5fd"
        ctx:fillText(stLine, 330 - w, 66)
    end,
    onStop = function(reason: string)
        api.log("Cross-Verifier stopped:", reason, "colourMatch=" .. tostring(verdict.colourMatch))
    end,
}
