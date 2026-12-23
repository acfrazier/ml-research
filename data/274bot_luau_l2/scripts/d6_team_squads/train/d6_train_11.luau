--!nonstrict
manifest {
    apiVersion = 2,
    name = "Squad Emergency Recall",
    version = "1.0.0",
    author = "274bot",
    description = "Latches a team-wide recall record on low supplies, walks to bank, deposits all, and exits.",
    category = "Team",
    tags = { "team", "recall", "bank", "safety" },
    settings = {
        forceRecall = { type = "boolean", default = true, label = "Trigger recall now" },
        minSharks = { type = "number", default = 3, min = 0, max = 28, label = "Minimum Sharks" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }
local SAFE_BANK = { x = 3221, z = 3216, level = 0 }

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("no team state")
        end

        local hp = api.stat("Hitpoints")
        local hpVal = hp and hp.level or 0
        local sharks = api.inventory.count("Shark")
        local minSharks = api.settings.num("minSharks", 3)

        if api.settings.bool("forceRecall", true) or sharks < minSharks or hpVal < 35 then
            api.team.signal("recall", {
                reason = "low_supply",
                caller = st.role,
                sharks = sharks,
            }, { scope = "team", latch = true })
            api.wait()
        end

        local recall = api.team.get("recall", "team")
        api.log("recall state", tostring(recall ~= nil), "hp=" .. tostring(hpVal), "sharks=" .. tostring(sharks))

        local w = api.walk.to(SAFE_BANK.x, SAFE_BANK.z, SAFE_BANK.level, { allow_teleports = true })
        if w.ok then
            local opened = api.bank.openNearest()
            if opened.status == "done" then
                api.bank.depositAll()
                api.bank.close()
            end
        end

        api.team.signal("stage", nil)
        api.wait()
        api.stop("squad recall finished")
    end,

    onStop = function(reason: string)
        api.team.leave()
        api.log("recall exited:", reason)
    end,
}
