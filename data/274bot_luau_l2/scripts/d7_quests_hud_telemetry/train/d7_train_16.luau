manifest {
    apiVersion = 2,
    name = "Full-Spectrum Flight Recorder HUD",
    version = "2.1.0",
    author = "flight-deck",
    description = "Combines status, stat, and quest telemetry with a full-canvas cockpit HUD.",
    category = "Telemetry",
    tags = { "flight-recorder", "quests", "status", "canvas" },
    settings = {
        focusQuest = { type = "string", default = "Cook's Assistant", label = "Tracked quest" },
        samples = { type = "number", default = 4, min = 2, max = 12, label = "Record ticks" },
    },
    capabilities = {},
}

local history: { number } = {}
local rec = {
    tick = 0, inGame = false, pos = "0,0,0", energy = 0, runOn = false,
    combat = false, anim = false, name = "", hp = 0, mining = 0,
    questTab = "unknown", questStage = "pending", pathCount = 0, probed = false,
}

return {
    tick = function(api: Api)
        rec.tick = api.status.tick()
        rec.inGame = api.status.inGame()
        local x, z, lvl = api.status.tile()
        rec.pos = string.format("%d,%d,%d", x or 0, z or 0, lvl or 0)
        rec.energy = api.status.runEnergy()
        rec.runOn = api.status.runEnabled()
        rec.combat = api.status.inCombat()
        rec.anim = api.status.animating()
        rec.name = api.status.name() or "pilot"
        table.insert(history, rec.energy)

        local hp = api.stat("Hitpoints")
        local mn = api.stat("Mining")
        rec.hp = if hp then hp.level else 0
        rec.mining = if mn then mn.base else 0

        local qname = api.settings.str("focusQuest", "Cook's Assistant")
        local qs = api.questStatus(qname)
        rec.questTab = if qs.ok and qs.status ~= nil then qs.status else "unknown"
        rec.pathCount = #api.questPaths()

        if not rec.probed then
            rec.probed = true
            local qp = api.questProgress(qname)
            if qp.kind == "done" and qp.value ~= nil and qp.value.row ~= nil then
                local st = qp.value.row.stage
                rec.questStage = if st.state == "known" then (st.value or "?") else "gap"
            end
        end

        if #history >= api.settings.num("samples", 4) then
            api.stop("Flight recorder captured " .. tostring(#history) .. " frames")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(20, 10)
        ctx:lineTo(310, 10)
        ctx:quadraticCurveTo(320, 10, 320, 20)
        ctx:lineTo(320, 132)
        ctx:quadraticCurveTo(320, 142, 310, 142)
        ctx:lineTo(20, 142)
        ctx:quadraticCurveTo(10, 142, 10, 132)
        ctx:lineTo(10, 20)
        ctx:quadraticCurveTo(10, 10, 20, 10)
        ctx:closePath()
        ctx.fillStyle = "rgba(10, 16, 28, 0.9)"
        ctx:fill()
        ctx:clip()

        local bar = ctx:createLinearGradient(10, 10, 320, 34)
        bar:addColorStop(0, "#0284c7")
        bar:addColorStop(1, "#4f46e5")
        ctx.fillStyle = bar
        ctx:fillRect(10, 10, 310, 24)

        local led = ctx:createRadialGradient(26, 22, 1, 26, 22, 6)
        led:addColorStop(0, if rec.inGame then "#4ade80" else "#f87171")
        led:addColorStop(1, "rgba(0,0,0,0)")
        ctx:beginPath()
        ctx:arc(26, 22, 6, 0, math.pi * 2)
        ctx.fillStyle = led
        ctx:fill()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#ffffff"
        ctx:fillText("Flight Recorder: " .. rec.name, 38, 26)

        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("T:%d Pos:%s Run:%d%%(%s)", rec.tick, rec.pos, rec.energy, if rec.runOn then "Y" else "N"), 20, 50)
        ctx:fillText(string.format("HP:%d Mining:%d Cbt:%s Anim:%s", rec.hp, rec.mining, tostring(rec.combat), tostring(rec.anim)), 20, 68)
        local qtxt = string.format("Q:%s[%s] Paths:%d", rec.questTab, rec.questStage, rec.pathCount)
        local ok, m = pcall(function() return ctx:measureText(qtxt) end)
        local qw = if ok and m ~= nil then m.width else #qtxt * 7
        ctx.fillStyle = "#fcd34d"
        ctx:fillText(qtxt, math.min(20, 310 - qw), 86)

        if #history >= 2 then
            ctx.strokeStyle = "#38bdf8"
            ctx.lineWidth = 2
            ctx.lineJoin = "round"
            ctx:beginPath()
            for i, e in ipairs(history) do
                local px = 20 + (i - 1) * 40
                local py = 132 - math.floor((e / 100) * 32)
                if i == 1 then ctx:moveTo(px, py) else ctx:lineTo(px, py) end
            end
            ctx:stroke()
        end
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Flight Recorder stopped:", reason, "frames=" .. tostring(#history))
    end,
}
