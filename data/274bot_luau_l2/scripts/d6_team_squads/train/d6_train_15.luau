--!nonstrict
manifest {
    apiVersion = 2,
    name = "Roster Health and Lead Failover",
    version = "1.0.0",
    author = "274bot",
    description = "Monitors active/suspended/absent roster health and hands off lead when leader supplies dip.",
    category = "Team",
    tags = { "team", "health", "failover", "hud" },
    settings = {
        minLeaderSharks = { type = "number", default = 4, min = 1, max = 20, label = "Min leader Sharks" },
    },
    capabilities = {},
}

local ROSTER = { "alice", "bob", "carol", "dave" }
local activeCount = 0

return {
    tick = function(api: Api)
        if not api.team.join(ROSTER) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("no team state")
        end

        local act, susp, abs = 0, 0, 0
        for _, m in ipairs(st.members) do
            if m.state == "active" then
                act += 1
            elseif m.state == "suspended" then
                susp += 1
            else
                abs += 1
            end
        end
        activeCount = act

        local hpRow = api.stat("Hitpoints")
        local hp = hpRow and hpRow.level or 0
        local sharks = api.inventory.count("Shark")

        api.team.signal("heartbeat", {
            tick = api.status.tick(),
            active = act,
            hp = hp,
            sharks = sharks,
        }, { scope = "member" })
        api.wait()

        local minLead = api.settings.num("minLeaderSharks", 4)
        if st.isLeader and sharks < minLead then
            api.log("leader low on Sharks (" .. tostring(sharks) .. "); handing off lead")
            api.team.lead()
            api.wait()
        end

        api.log("roster health", "active=" .. tostring(act), "susp=" .. tostring(susp), "abs=" .. tostring(abs), "phase=" .. tostring(api.team.get("phase", "team")))
        api.team.signal("heartbeat", nil)
        api.wait()
        api.stop("roster health check finished")
    end,

    onPaint = function(ctx: PaintContext)
        local st = api.team.state()
        ctx.fillStyle = "rgba(20, 20, 26, 0.85)"
        ctx:fillRect(10, 10, 220, 48)
        ctx.fillStyle = "#ffd54f"
        ctx.font = "12px monospace"
        local total = st and st.size or 0
        ctx:fillText("Active roster: " .. tostring(activeCount) .. "/" .. tostring(total), 18, 28)
        ctx:fillText("Leader role: " .. tostring(st and st.leader or 0), 18, 46)
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
