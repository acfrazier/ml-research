manifest {
    apiVersion = 2,
    name = "Quest Flag and Rule Gap Analyzer",
    version = "1.0.0",
    author = "quest-qa",
    description = "Classifies known vs gap progress fields and draws a polygon beacon overlay.",
    category = "Quests",
    tags = { "quests", "qa", "diagnostics" },
    settings = {
        quest = { type = "string", default = "Cook's Assistant", label = "Quest to diagnose" },
    },
    capabilities = {},
}

local diag = {
    quest = "",
    pathCount = 0,
    stageKnown = false,
    ruleKnown = false,
    ruleGap = "",
    tTrue = 0,
    tFalse = 0,
    tUnknown = 0,
    journal = false,
}

return {
    tick = function(api: Api)
        local target = api.settings.str("quest", "Cook's Assistant")
        diag.quest = target
        diag.pathCount = #api.questPaths()

        local out = api.questProgress(target)
        if out.kind == "done" and out.value ~= nil and out.value.row ~= nil then
            local r = out.value.row
            diag.stageKnown = r.stage.state == "known"
            diag.ruleKnown = r.rule.state == "known"
            diag.ruleGap = r.rule.gap or ""
            diag.journal = r.journal_read
            diag.tTrue, diag.tFalse, diag.tUnknown = 0, 0, 0
            for _, f in ipairs(r.flags) do
                if f.truth == "true" then diag.tTrue += 1
                elseif f.truth == "false" then diag.tFalse += 1
                else diag.tUnknown += 1 end
            end
        end
        api.log("GapDiag", diag.quest, "stageKnown=" .. tostring(diag.stageKnown), "ruleGap=" .. diag.ruleGap)
        api.stop("Diagnosis recorded")
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(16, 16)
        ctx:lineTo(276, 16)
        ctx:lineTo(286, 26)
        ctx:lineTo(286, 114)
        ctx:lineTo(16, 114)
        ctx:closePath()
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)"
        ctx:fill()
        ctx.strokeStyle = if diag.ruleKnown then "#22c55e" else "#f59e0b"
        ctx.lineWidth = 1.5
        ctx:stroke()

        local beacon = ctx:createRadialGradient(34, 34, 2, 34, 34, 10)
        beacon:addColorStop(0, if diag.ruleKnown then "#86efac" else "#fde047")
        beacon:addColorStop(1, "rgba(0, 0, 0, 0)")
        ctx:beginPath()
        ctx:arc(34, 34, 10, 0, math.pi * 2)
        ctx.fillStyle = beacon
        ctx:fill()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#f8fafc"
        ctx:fillText("Rule Gap Analyzer: " .. diag.quest, 50, 38)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#cbd5e1"
        ctx:fillText(string.format("Stage:%s  Rule:%s(%s)", tostring(diag.stageKnown), tostring(diag.ruleKnown), diag.ruleGap), 24, 62)
        ctx:fillText(string.format("Flags T:%d F:%d U:%d  Journal:%s", diag.tTrue, diag.tFalse, diag.tUnknown, tostring(diag.journal)), 24, 82)
        ctx:fillText("Released paths indexed: " .. tostring(diag.pathCount), 24, 100)
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Gap Analyzer done:", reason, "ruleGap=" .. diag.ruleGap)
    end,
}
