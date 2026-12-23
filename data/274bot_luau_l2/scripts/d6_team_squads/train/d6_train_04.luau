--!nonstrict
manifest {
    apiVersion = 2,
    name = "Squad Vitals Telemetry",
    version = "1.0.0",
    author = "274bot",
    description = "Broadcasts HP, Prayer, and Shark counts as a flat-record member signal across a trio.",
    category = "Team",
    tags = { "team", "telemetry", "vitals" },
    settings = {
        foodName = { type = "string", default = "Shark", label = "Food item" },
    },
    capabilities = {},
}

local TRIO = { "alice", "bob", "carol" }

return {
    tick = function(api: Api)
        if not api.team.join(TRIO) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team missing")
        end

        local hpStat = api.stat("Hitpoints")
        local prayStat = api.stat("Prayer")
        local food = api.inventory.count(api.settings.str("foodName", "Shark"))
        local hp = hpStat and hpStat.level or 0
        local pray = prayStat and prayStat.level or 0

        api.team.signal("vitals", {
            hp = hp,
            prayer = pray,
            food = food,
            ready = hp >= 50 and food >= 1,
        }, { scope = "member" })
        api.wait()

        for role = 1, st.size do
            local stg = api.team.get("stage", role)
            api.log("member role", role, "stage=" .. tostring(stg))
        end

        api.team.signal("vitals", nil)
        api.wait()
        api.stop("vitals telemetry done")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
