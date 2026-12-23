manifest {
    apiVersion = 2,
    name = "Released Quest Readiness Matrix",
    version = "1.0.0",
    author = "matrix-ops",
    description = "Scores released quest readiness with full status telemetry and rich canvas HUD.",
    category = "Quests",
    tags = { "quests", "matrix", "telemetry", "canvas" },
    settings = {
        probeTarget = { type = "string", default = "Dragon Slayer", label = "Quest to deep-probe" },
    },
    capabilities = {},
}

local matrix = {
    player = "", tick = 0, inGame = false, tileStr = "", energy = 0, runOn = false,
    combat = false, anim = false, paths = 0,
    target = "", tab = "unknown", stage = "unknown", ruleGap = "none", flags = 0, journal = false,
}

return {
    tick = function(api: Api)
        matrix.tick = api.status.tick()
        matrix.inGame = api.status.inGame()
        local x, z, lvl = api.status.tile()
        matrix.tileStr = string.format("%d,%d,%d", x or 0, z or 0, lvl or 0)
        matrix.energy = api.status.runEnergy()
        matrix.runOn = api.status.runEnabled()
        matrix.combat = api.status.inCombat()
        matrix.anim = api.status.animating()
        matrix.player = api.status.name() or "unknown"

        matrix.paths = #api.questPaths()
        matrix.target = api.settings.str("probeTarget", "Dragon Slayer")
        local qs = api.questStatus(matrix.target)
        matrix.tab = if qs.ok and qs.status ~= nil then qs.status else "unknown"

        local qp = api.questProgress(matrix.target)
        if qp.kind == "done" and qp.value ~= nil and qp.value.row ~= nil then
            local row = qp.value.row
            matrix.stage = if row.stage.state == "known" then (row.stage.value or "?") else "unknown"
            matrix.ruleGap = if row.rule.state == "known" then "none" else (row.rule.gap or "unknown")
            matrix.flags = #row.flags
            matrix.journal = row.journal_read
        end

        api.log("Matrix ready:", matrix.target, matrix.tab, "stage=" .. matrix.stage, "gap=" .. matrix.ruleGap)
        api.stop("Readiness matrix built")
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(22, 12)
        ctx:lineTo(318, 12)
        ctx:quadraticCurveTo(328, 12, 328, 22)
        ctx:lineTo(328, 124)
        ctx:quadraticCurveTo(328, 134, 318, 134)
        ctx:lineTo(22, 134)
        ctx:quadraticCurveTo(12, 134, 12, 124)
        ctx:lineTo(12, 22)
        ctx:quadraticCurveTo(12, 12, 22, 12)
        ctx:closePath()
        ctx.fillStyle = "rgba(15, 23, 42, 0.92)"
        ctx:fill()
        ctx:clip()

        local titleGrad = ctx:createLinearGradient(12, 12, 328, 36)
        titleGrad:addColorStop(0, "#1d4ed8")
        titleGrad:addColorStop(1, "#0f766e")
        ctx.fillStyle = titleGrad
        ctx:fillRect(12, 12, 316, 24)

        local lamp = ctx:createRadialGradient(26, 24, 1, 26, 24, 6)
        lamp:addColorStop(0, if matrix.inGame and not matrix.combat then "#4ade80" else "#f87171")
        lamp:addColorStop(1, "rgba(0,0,0,0)")
        ctx:beginPath()
        ctx:arc(26, 24, 6, 0, math.pi * 2)
        ctx.fillStyle = lamp
        ctx:fill()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#ffffff"
        ctx:fillText("Quest Matrix: " .. matrix.target, 38, 28)

        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Tab:%s Stage:%s Gap:%s", matrix.tab, matrix.stage, matrix.ruleGap), 22, 54)
        ctx:fillText(string.format("Flags:%d Journal:%s Paths:%d", matrix.flags, tostring(matrix.journal), matrix.paths), 22, 74)
        ctx:fillText(string.format("%s @%s T:%d", matrix.player, matrix.tileStr, matrix.tick), 22, 96)
        local tail = string.format("Run:%d%%(%s) Anim:%s", matrix.energy, if matrix.runOn then "ON" else "OFF", tostring(matrix.anim))
        local ok, m = pcall(function() return ctx:measureText(tail) end)
        local w = if ok and m ~= nil then m.width else #tail * 7
        ctx.fillStyle = "#93c5fd"
        ctx:fillText(tail, 316 - w, 118)
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Matrix stopped:", reason, "target=" .. matrix.target, "tab=" .. matrix.tab)
    end,
}
