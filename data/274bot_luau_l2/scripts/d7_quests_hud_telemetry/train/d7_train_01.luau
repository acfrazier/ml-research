manifest {
    apiVersion = 2,
    name = "Quest Tab Snapshot Auditor",
    version = "1.0.0",
    author = "quest-lab",
    description = "Reads quest-tab rows and draws a rounded status card.",
    category = "Telemetry",
    tags = { "quests", "hud", "audit" },
    settings = {
        sampleTicks = { type = "number", default = 3, min = 1, max = 10, label = "Sample ticks" },
    },
    capabilities = {},
}

local TARGETS = { "Cook's Assistant", "Dragon Slayer", "Lost City" }
local statuses: { { name: string, status: string, seq: number } } = {}
local lastTick = 0

local function statusColor(st: string): string
    if st == "complete" then return "#4ade80" end
    if st == "inProgress" then return "#facc15" end
    if st == "notStarted" then return "#f87171" end
    return "#94a3b8"
end

return {
    tick = function(api: Api)
        lastTick = api.status.tick()
        statuses = {}
        for _, qname in ipairs(TARGETS) do
            local res = api.questStatus(qname)
            if res.ok and res.status ~= nil then
                table.insert(statuses, { name = qname, status = res.status, seq = res.as_of_sequence or 0 })
            else
                table.insert(statuses, { name = qname, status = res.error or "unknown", seq = 0 })
            end
        end
        if lastTick >= api.settings.num("sampleTicks", 3) then
            api.log("Quest audit complete at tick", lastTick)
            api.stop("Audited " .. tostring(#statuses) .. " quests")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(18, 12)
        ctx:lineTo(232, 12)
        ctx:quadraticCurveTo(240, 12, 240, 20)
        ctx:lineTo(240, 96)
        ctx:quadraticCurveTo(240, 104, 232, 104)
        ctx:lineTo(18, 104)
        ctx:quadraticCurveTo(10, 104, 10, 96)
        ctx:lineTo(10, 20)
        ctx:quadraticCurveTo(10, 12, 18, 12)
        ctx:closePath()
        ctx.fillStyle = "rgba(15, 23, 42, 0.85)"
        ctx:fill()
        ctx.strokeStyle = "#38bdf8"
        ctx.lineWidth = 1.5
        ctx:stroke()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText("Quest Tab Audit (t=" .. tostring(lastTick) .. ")", 20, 30)
        for i, row in ipairs(statuses) do
            local y = 34 + i * 20
            ctx:beginPath()
            ctx:arc(24, y - 4, 4, 0, math.pi * 2)
            ctx.fillStyle = statusColor(row.status)
            ctx:fill()
            ctx.fillStyle = "#f8fafc"
            ctx:fillText(string.format("%s: %s", row.name, row.status), 34, y)
        end
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Quest Auditor stopped:", reason, "quests=" .. tostring(#statuses))
    end,
}
